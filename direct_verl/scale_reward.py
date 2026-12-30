"""Independent REINFORCE replica for Direct scaling probes and parallel A/B training.

Node 1 alone updates the optimizer. The reward replica (on node 2 after
teacher sleep for optimized two-node layouts, otherwise on node 3) synchronizes
from the live student. Both use the same verl dispatch and Megatron
topology. Pairing is by *global* rank, with parameter, shard and data checks.
"""
from __future__ import annotations

import math
import time

import torch
import torch.distributed as dist

from . import engine, scale_engine as wire
from .gradients import (BATCH, DOMAINS, bank, blocks, inventory, require, shards_for, snapshot,
                        squared_norm, sum_world)
from .probe import RNG
from .scale_rollout import dual_training_start


# Freeze the arm *and* pool assignment for the lifetime of both worker groups.
_OPTIMIZED = ("optimized_a", "optimized_b")
_SHARED = ("dual_recovery", *_OPTIMIZED)
_TRAINING = ("a", "b", *_OPTIMIZED)


def _reserve(update, banks):
    available = torch.tensor(engine.psutil.virtual_memory().available, dtype=torch.int64, device="cuda")
    dist.all_reduce(available, op=dist.ReduceOp.MIN)
    needed = banks * update.details["bank_bytes_per_node"] + 48 * engine.GIB
    require(available.item() >= needed, f"insufficient host RAM for {banks} scale buffers")


def _sync(u, data, sock, source):
    # Copy only the current model tensors, excluding the optimizer's FP32
    # masters. This happens while both Megatron groups are in train mode.
    named = [(f"{i}.{key}", p) for i, chunk in enumerate(u.engine.module)
             for key, p in chunk.named_parameters()]
    require(named and all(p.is_cuda and p.is_contiguous() for _, p in named),
            "weights not resident on the expected worker")
    digest = wire.fingerprint(data, dist.get_rank(), u.step, u.engine.get_data_parallel_rank(),
                              named, u.shards)
    wire.check_layout(sock, digest)
    size = wire.transfer(sock, (p for _, p in named), source)
    return int(sum_world(torch.tensor(size, device="cuda", dtype=torch.int64)).item())


def _relative(diff, norm):
    require(math.isfinite(diff) and math.isfinite(norm) and norm > 0, "empty or nonfinite reference")
    return math.sqrt(diff / norm)


@torch.no_grad()
def _compare_macro(shards, actual, expected):
    """Keep both the extra H2D reads and the comparison outside measured merge."""
    device = shards[0].grad.device
    stats = torch.zeros(2, dtype=torch.float64, device=device)
    for shard, _, flat in blocks(shards):
        if shard.unique:
            a, b = actual[flat].to(device), expected[flat].to(device)
            stats[0] += (a - b).square().sum(dtype=torch.float64)
            stats[1] += b.square().sum(dtype=torch.float64)
    return _relative(*sum_world(stats).tolist())


@torch.no_grad()
def merge(shards, counts, lr, saved, h, baseline_h=None):
    """Consume three CPU snapshots and the final live GPU gradient.

    The loss already uses the global denominator. Undo that scaling for
    influence only. Keep the native sum for the single Adam step.
    """
    require(len(saved) == len(DOMAINS)-1 and len(counts) == len(DOMAINS) and min(counts) > 0,
            "missing local domain")
    device = shards[0].grad.device
    stats = torch.zeros((len(DOMAINS), 3), dtype=torch.float64, device=device)
    ref = torch.zeros(2, dtype=torch.float64, device=device)
    for shard, local, flat in blocks(shards):
        target = shard.grad[local]
        reward = h[flat].to(device)
        if shard.unique and baseline_h is not None:
            expected = baseline_h[flat].to(device)
            ref[0] += (reward - expected).square().sum(dtype=torch.float64)
            ref[1] += expected.square().sum(dtype=torch.float64)
        total = None
        for d in range(len(DOMAINS)):
            g = saved[d][flat].to(device) if d < len(saved) else target
            if shard.unique:
                stats[d, 0] += g.square().sum(dtype=torch.float64)
                stats[d, 1 + int(shard.expert)] += (g * reward).sum(dtype=torch.float64)
            if total is None:
                total = g.clone()
            else:
                total.add_(g)
        target.copy_(total)
    metrics, influence = {}, {}
    if baseline_h is not None:
        metrics["scale_reward_relative"] = _relative(*sum_world(ref).tolist())
    for d, (norm, dense, expert) in enumerate(sum_world(stats).tolist()):
        require(all(math.isfinite(x) for x in (norm, dense, expert)), "bad distributed norm or dot")
        scale = sum(counts) / counts[d]
        name = DOMAINS[d]
        metrics["domain_norm_" + name] = math.sqrt(norm) * scale
        metrics["dense_dot_" + name] = lr * scale * dense
        metrics["expert_dot_" + name] = lr * scale * expert
        influence[name] = lr * scale * (dense + expert)
    return metrics, influence


class Student(engine.ActorUpdate):
    """Override grouped backward only. The native Direct optimizer remains in charge."""
    def __init__(self, actor, step, sock, *, training=False, dual_recovery=False, optimized_dual=False):
        super().__init__(actor, step, False)
        require(not dual_recovery or (not training and step == 56), "unexpected recovery control")
        if optimized_dual:
            require(training and not dual_recovery and (55 < step <= 200 or wire.p01_active(step)),
                    "unexpected optimized training control")
            self.details["scale_optimized_dual"] = 1
        self.dual_recovery = dual_recovery
        self.reference = dual_recovery or (not training and step == 1)
        if dual_recovery:
            self.details["scale_dual_recovery"] = 1
        self.details["scale_training"] = int(training)
        self.sock = sock
        self.reference_h = None

    def _macro(self, data):
        # Called only by the same-rollout serial control.
        require(self.reference and self.reference_h is None, "unexpected reference calculation")
        self.reference_h = super()._macro(data)
        return self.reference_h

    def _grouped(self, data, counts, tag, *, reward=True):
        require(tag == "direct" and reward, "unexpected scale mode")
        _reserve(self, 6 if self.reference else 4)
        sock = self.sock
        self.details.update(scale_weight_step=self.step - 1, scale_baseline=int(self.reference),
                            scale_reward_world=8, scale_reward_optimizer_steps=0,
                            scale_reward_scheduler_steps=0)
        with self.clock.phase("scale_sync"):
            self.details["scale_weight_bytes"] = _sync(self, data, sock, True)
        if wire.p01_active(self.step):
            if wire.h35_active(self.step):
                from .pack22_grad import student_rounds
            else:
                from .p01_grad import student_rounds
            require(self.details.get("scale_optimized_dual") == 1 and "p01_row" in data,
                    "unexpected P01 student layout")
            return student_rounds(self, data, counts)
        if self.reference:
            initial = RNG(self.tracker)
            if not self.dual_recovery:
                from . import scale_packing
                packing, packed = scale_packing.compare(self, data, counts)
                self.details.update(packing)
                initial.restore()
            else:
                # The A55 replay compares the existing serial algorithm with
                # parallel execution. No additional packing experiments.
                dist.barrier()
                torch.cuda.synchronize()
            start_reference = time.monotonic()
            serial_out, serial = super()._grouped(data, counts, "serial")
            del serial_out
            if not self.dual_recovery:
                self.details["packing_merged_relative"] = squared_norm(self.shards, packed)[1]
                del packed
            reference_merged = snapshot(self.shards)
            serial_end = RNG(self.tracker)
            initial.restore()
            torch.cuda.synchronize()
            elapsed = torch.tensor(time.monotonic() - start_reference, dtype=torch.float64, device="cuda")
            dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
            self.details["scale_reference_seconds"] = elapsed.item()

        dist.barrier()
        calibrated = wire.start_reward(sock)
        saved = []
        output = {"loss": [], "metrics": {}, "model_output": {}}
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
            times = wire.get_timing(sock, calibrated, start, end)
            for key in times:
                value = torch.tensor(times[key], dtype=torch.float64, device="cuda")
                op = dist.ReduceOp.MIN if key == "scale_overlap_seconds" else dist.ReduceOp.MAX
                dist.all_reduce(value, op=op)
                self.details[key] = value.item()
        with self.clock.phase("scale_receive"):
            h = bank(self.shards)
            n = wire.transfer(sock, [h], False)
            size = int(sum_world(torch.tensor(n, dtype=torch.int64, device="cuda")).item())
            require(size == self.details["bank_bytes_per_node"], "incorrect transmitted gradient size")
            self.details.update(scale_reward_bytes=size, scale_transport_verified=1)
        with self.clock.phase("scale_merge"):
            metrics, influence = merge(self.shards, counts, self.lr, saved, h,
                                       None if self.dual_recovery else self.reference_h)
            self.details.update(metrics)
            del saved
        if self.reference:
            if self.dual_recovery:
                dist.barrier()
                torch.cuda.synchronize()
                start_comparison = time.monotonic()
                self.details["scale_reward_relative"] = _compare_macro(self.shards, h, self.reference_h)
            require(serial_end.same(), "parallel execution changed training RNG")
            self.details["scale_merged_relative"] = squared_norm(self.shards, reference_merged)[1]
            peak = max(abs(x) for x in serial.values())
            require(peak > 0, "empty influence reference")
            delta = max(abs(serial[d] - influence[d]) for d in DOMAINS)
            self.details["scale_influence_relative"] = delta / peak
            if dist.get_rank() == 0:
                print("[direct] scale comparisons", {key: self.details[key] for key in
                      (*wire.LIMITS, "packing_merged_relative", "packing_tolerance")
                      if key in self.details}, flush=True)
            for key, bound in wire.LIMITS.items():
                require(0 <= self.details[key] <= bound, f"{key}={self.details[key]} exceeds {bound}")
            if self.dual_recovery:
                torch.cuda.synchronize()
                elapsed = torch.tensor(time.monotonic() - start_comparison, dtype=torch.float64, device="cuda")
                dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
                self.details["scale_comparison_seconds"] = elapsed.item()
        del h
        self.reference_h = None
        return output, influence


class Reward(engine.ActorUpdate):
    """An actor-only group with the native macro estimator, no parameter updates."""
    def __init__(self, actor, step, sock):
        super().__init__(actor, step, False)
        self.sock = sock
        self.called = False

    def optimizer_step(self):
        raise RuntimeError("Reward replica cannot step Adam")

    def scheduler_step(self):
        # TrainingWorker requests a step after the last mini-batch. Suppress
        # the call to the native scheduler entirely on this replica.
        require(self.called, "reward scheduler request before backward")
        return None

    def _backward(self, data, fn):
        if getattr(self, "fast2_probe", False):
            self.last_output = None
        self.last_output = super()._backward(data, fn)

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
        data, counts = engine._draw(data, self.engine.get_data_parallel_group())
        with self.clock.phase("reward_sync"):
            self.weight_bytes = _sync(self, data, self.sock, False)
        if wire.p01_active(self.step):
            if wire.h35_active(self.step):
                from .pack22_grad import reward_rounds
            else:
                from .p01_grad import reward_rounds
            require(getattr(self, "fast2_probe", False) and "p01_row" in data,
                    "unexpected P01 reward layout")
            return reward_rounds(self, data, counts)
        wire.wait_for_signal(self.sock)
        with self.clock.phase("reward_macro"):
            start = time.monotonic()
            h = self._macro(data)
            torch.cuda.synchronize()
            end = time.monotonic()
        wire.send_timing(self.sock, start, end, self.clock.stats["reward_macro"][1])
        self.reward_bytes = wire.transfer(self.sock, [h], True)
        # The native wrapper postprocesses its final microbatch and releases
        # model/grad storage on context exit. No reward loss enters the actor.
        return self.last_output

    def backward_only(self, call, data):
        require(self.engine.is_optimizer_offload_enabled and self.engine.is_param_offload_enabled
                and dist.get_world_size() == 8, "expected isolated reward world")
        with engine._override(self.engine, to=self.move_tensors, train_batch=self.train,
                              optimizer_step=self.optimizer_step, lr_scheduler_step=self.scheduler_step):
            call(data)
        require(self.called and "offload" in self.clock.stats and
                self.details["optimizer_steps"] == self.details["scheduler_steps"] == 0,
                "reward offload or no-update check failed")
        return dict(rank=dist.get_rank(), step=self.step, optimizer_steps=0, scheduler_steps=0,
                    weight_bytes=self.weight_bytes, reward_bytes=self.reward_bytes)


def _schedule(c):
    """Freeze the run mode and resume boundary in both worker groups."""
    three = c.get("three_spot", False)
    arm, start, stop = c.direct_arm, c.segment_start, c.segment_limit
    if c.get("optimized_dual", False) is not False:
        require(c.get("optimized_dual") is True and c.get("dual_training") is True
                and c.get("dual_recovery", False) is False and three is False
                and c.get("fast_validation") is True and c.get("validation_only", False) is False
                and type(c.scale_nodes) is int and c.scale_nodes == 2 and arm in ("a", "b")
                and dual_training_start(start, arm) and type(stop) is int
                and (start > 0 or (c.get("p01") == "a0" and wire.h35_active(1)))
                and stop == (start+1 if wire.p01_active(start+1) else 200),
                "invalid optimized dual training segment")
        return "optimized_" + arm, start, stop
    if c.get("dual_recovery", False) is not False:
        require(c.get("dual_recovery") is True and c.get("dual_training", False) is False
                and three is False and c.get("fast_validation") is True and arm == "a"
                and c.scale_nodes == 2 and type(start) is int and type(stop) is int
                and (start, stop) == (55, 56), "parallel two-node replay requires A55 to A56")
        return "dual_recovery", start, stop
    require(type(three) is bool and c.scale_nodes in ((3,) if three else (3, 4))
            and type(start) is int and type(stop) is int, "invalid scale configuration")
    if arm == "probe":
        require((start, stop) == (0, 2), "unexpected scale probe segment")
        return ("calibration" if three else "speed", start, stop)
    require(three and arm in ("a", "b") and 0 <= start <= stop <= 200 and stop > 0,
            "training only supported on three-node Direct A/B")
    return arm, start, stop


def _begin(worker, schedule, step):
    mode, start, stop = schedule
    if mode in _OPTIMIZED and start == 0:
        require(schedule == ("optimized_a", 0, 1) and step == 1 and wire.h35_active(step),
                "missing initial-weight no-update binding on worker")
    require(getattr(worker, "scale_schedule", schedule) == schedule
            and step == getattr(worker, "scale_done", start) + 1 and start < step <= stop
            and (mode != "calibration" or step == 1)
            and not hasattr(worker, "scale_endpoint"), "stale, out-of-order or overlapping reward RPC")
    worker.scale_schedule = schedule


def _step(data, worker):
    step = int(data["di_step"][0])
    require(step == worker.scale_endpoint[0] and (data["di_step"] == step).all().item()
            and "di_aligned_probe" not in data
            and not data["di_probe"].any().item() and not worker.enable_routing_replay,
            "incorrect Direct scale update")
    return step


def _aligned_step(data, worker):
    require(getattr(worker, "scale_schedule", None) == ("calibration", 0, 2)
            and getattr(worker, "scale_done", None) == 1
            and not hasattr(worker, "scale_endpoint") and not hasattr(worker, "scale_listener")
            and (data["di_step"] == 2).all().item() and data["di_probe"].all().item()
            and data["di_aligned_probe"].all().item() and not worker.enable_routing_replay,
            "aligned calibration requires a completed parallel first step")
    return 2


def install_worker(runner):
    import ray
    from verl.single_controller.base.decorator import Dispatch, make_nd_compute_dataproto_dispatch_fn, register
    from verl.trainer.ppo.ray_trainer import Role
    from verl.workers.engine_workers import ActorRolloutRefWorker

    class StudentWorker(ActorRolloutRefWorker):
        @register(dispatch_mode=Dispatch.ONE_TO_ALL)
        def open_replica_channel(self, step, schedule):
            _begin(self, schedule, step)
            self.scale_listener, self.scale_endpoint = wire.listen(
                ray.util.get_node_ip_address(), step, dist.get_rank())
            return self.scale_endpoint

        @register(dispatch_mode=make_nd_compute_dataproto_dispatch_fn(mesh_name="actor"))
        def update_actor(self, data):
            if "di_aligned_probe" in data:
                step = _aligned_step(data, self)
                result = engine.ActorUpdate(self.actor.engine, step, True, aligned_probe=True).run(
                    super().update_actor, data)
                self.scale_done = step
                return result
            step = _step(data, self)
            with self.scale_listener as listener:
                del self.scale_listener
                with wire.channel(self.scale_endpoint, step, dist.get_rank(), listener) as sock:
                    result = Student(self.actor.engine, step, sock,
                                     dual_recovery=self.scale_schedule[0] == "dual_recovery",
                                     optimized_dual=self.scale_schedule[0] in _OPTIMIZED,
                                     training=self.scale_schedule[0] in _TRAINING).run(
                                         super().update_actor, data)
            self.scale_done = step
            del self.scale_endpoint
            return result

    require(Role.ActorRollout in runner.role_worker_mapping
            and Role.ActorRolloutRef not in runner.role_worker_mapping, "unexpected actor role")
    runner.role_worker_mapping[Role.ActorRollout] = ray.remote(StudentWorker)


def _parked(actor):
    """Check the pinned Megatron DDP offload, not just the request to sleep."""
    require(actor.is_param_offload_enabled and actor.is_optimizer_offload_enabled,
            "shared GPU reward offload is disabled")
    buffers = [buf for module in actor.module
               for group in (module.buffers, module.expert_parallel_buffers) for buf in group]
    require(buffers and all(buf.param_data.untyped_storage().nbytes() == 0
                            and buf.grad_data.untyped_storage().nbytes() == 0
                            and buf.param_data.cpu_data.device.type == "cpu"
                            for buf in buffers), "reward parameter or gradient storage still on GPU")
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    return dict(rank=dist.get_rank(), buffers=len(buffers), threads=torch.get_num_threads(),
                reserved_gib=torch.cuda.memory_reserved() / engine.GIB)


def _check_parked(rows):
    require(len(rows) == 8 and sorted(r["rank"] for r in rows) == list(range(8))
            and all(r["threads"] == 1 and r["buffers"] > 0
                    and 0 <= r["reserved_gib"] < math.inf for r in rows),
            "incomplete shared GPU offload receipts")


def _reward_class():
    import ray
    from verl.single_controller.base.decorator import Dispatch, make_nd_compute_dataproto_dispatch_fn, register
    from verl.workers.engine_workers import ActorRolloutRefWorker

    dispatch = make_nd_compute_dataproto_dispatch_fn(mesh_name="actor")
    # Preserve *all eight* references from the asynchronous reward RPC.
    dispatch["collect_fn"] = lambda wg, refs: refs

    class RewardWorker(ActorRolloutRefWorker):
        @register(dispatch_mode=Dispatch.ONE_TO_ALL)
        def prepare_shared_reward(self):
            # One pageable CPU accumulator per rank. Avoid eight competing
            # multi-threaded pools when scanning the same host's DRAM.
            torch.set_num_threads(1)
            return _parked(self.actor.engine)

        @register(dispatch_mode=Dispatch.ONE_TO_ALL)
        def pair_replica(self, endpoints, schedule):
            rank = dist.get_rank()
            require(len(endpoints) == 8 and endpoints[rank][1] == rank, "incorrect reward peer")
            _begin(self, schedule, endpoints[rank][0])
            self.scale_endpoint = endpoints[rank]

        @register(dispatch_mode=dispatch, blocking=False)
        def reward_backward(self, data):
            step = _step(data, self)
            dual = self.scale_schedule[0] in _SHARED
            if dual:
                torch.set_num_threads(1)
            with wire.channel(self.scale_endpoint, step, dist.get_rank()) as sock:
                actor = Reward(self.actor.engine, step, sock)
                if dual:
                    actor.fast2_probe = True
                stats = actor.backward_only(super().update_actor, data)
                if dual:
                    del actor.last_output
                    stats["offload"] = _parked(self.actor.engine)
                    stats["timings"] = actor.fast2_timings
            self.scale_done = step
            del self.scale_endpoint
            return stats

    return ray.remote(RewardWorker)


def init_replica(trainer):
    import ray
    from verl.single_controller.ray.base import RayClassWithInitArgs
    from d3_verl.topology import _worker_location

    c = trainer.config
    manager = trainer.checkpoint_manager
    mode, start, _ = _schedule(c.mopd)
    dual = mode in _SHARED
    pool = trainer.resource_pool_manager.resource_pool_dict["teacher_pool" if dual else "reward_pool"]
    if dual:
        trainer.phase_runtime.assert_training_ready()
        require(trainer.phase_runtime.teachers.resource_pool is pool and pool.max_colocate_count >= 3,
                "expected a third Ray worker slot on the sleeping teacher pool")
    require(pool.world_size == 8 and pool.pgs and manager.student_asleep
            and len(manager.replicas) == c.mopd.scale_nodes * 2,
            "expected sleeping student and existing eight-GPU pool")
    cls = RayClassWithInitArgs(cls=_reward_class(), config=c.actor_rollout_ref,
                               distillation_config=c.get("distillation"), role="actor")
    reward = trainer.ray_worker_group_cls(resource_pool=pool, ray_cls_with_init=cls,
                                         device_name=trainer.device_name)
    trainer.reward_replica_wg = reward
    witnesses = [w for r in (manager.replicas[2:4] if dual else manager.replicas[4:6]) for w in r.workers]
    require(len(witnesses) == reward.world_size == trainer.actor_rollout_wg.world_size == 8,
            "expected two TP4 replicas on reward pool")
    devices = ray.get([w.__ray_call__.remote(_worker_location)
                       for w in list(reward.workers) + witnesses + list(trainer.actor_rollout_wg.workers)],
                      timeout=120)
    check_placement(devices)
    trainer.phase_runtime.recorder.event("reward_replica", "VERIFIED", devices=devices[:8])
    with trainer.phase_runtime.recorder.stage("reward_replica_init"):
        reward.init_model()
        if dual:
            rows = reward.prepare_shared_reward()
            _check_parked(rows)
            trainer.phase_runtime.assert_training_ready()
            trainer.phase_runtime.recorder.event("shared_reward_idle", "VERIFIED", step=start, workers=rows)


def check_placement(devices):
    require(len(devices) == 24 and len(set(devices[:8])) == 8 and set(devices[:8]) == set(devices[8:16])
            and len({node for node, _ in devices[:8]}) == 1 and len(set(devices[16:])) == 8
            and len({node for node, _ in devices[16:]}) == 1 and devices[0][0] != devices[16][0],
            "reward actor must occupy precisely the selected remote rollout node")


def confirm(rows, metrics, step):
    require(len(rows) == 8 and sorted(r["rank"] for r in rows) == list(range(8))
            and all(r["step"] == step and r["optimizer_steps"] == r["scheduler_steps"] == 0
                    and r["weight_bytes"] == metrics["scale_weight_bytes"] for r in rows)
            and sum(r["reward_bytes"] for r in rows) == metrics["scale_reward_bytes"],
            "unconfirmed reward replica or unexpected optimizer call")


def update(trainer, batch):
    """Use the original verl conversion exactly once for both actor groups."""
    import ray
    from verl.trainer.ppo.ray_trainer import RayPPOTrainer

    actor, replica = trainer.actor_rollout_wg, trainer.reward_replica_wg
    step = trainer.global_steps
    schedule = _schedule(trainer.config.mopd)
    mode, start, stop = schedule
    require(trainer.checkpoint_manager.student_asleep and start < step <= stop
            and (mode != "calibration" or step == 1),
            "unexpected active rollout or update version")
    if mode in _SHARED:
        trainer.phase_runtime.assert_training_ready()
        trainer.phase_runtime.recorder.event("shared_reward_ready", "VERIFIED", step=step)
    endpoints = actor.open_replica_channel(step, schedule)
    require(len(endpoints) == 8 and [e[:2] for e in endpoints] == [(step, i) for i in range(8)],
            "invalid rank pairing")
    replica.pair_replica(tuple(endpoints), schedule)

    class Both:
        def update_actor(self, data):
            self.pending = replica.reward_backward(data)
            return actor.update_actor(data)

    proxy = Both()
    trainer.actor_rollout_wg = proxy
    try:
        result = RayPPOTrainer._update_actor(trainer, batch)
    finally:
        trainer.actor_rollout_wg = actor
    rows = ray.get(proxy.pending, timeout=300)
    metrics = engine.read_result(result)["metrics"]
    confirm(rows, metrics, step)
    if mode != "speed":
        wire.verify_metrics(metrics, step, training=mode in _TRAINING,
                            dual_recovery=mode == "dual_recovery", optimized_dual=mode in _OPTIMIZED)
    if mode in _SHARED:
        from d4_teachers.common import write
        offload = [r["offload"] for r in rows]
        _check_parked(offload)
        trainer.phase_runtime.assert_training_ready()
        require(all(len(row["timings"]) == len(DOMAINS) for row in rows), "missing reward timing")
        proof = trainer.folder / f"shared_reward_{step}.json"
        require(not proof.exists(), "duplicate shared reward result")
        write(proof, dict(identity=trainer.config.mopd.identity, step=step,
                          workers=sorted(rows, key=lambda r: r["rank"])))
        if mode in _OPTIMIZED:
            wire.verify_shared_reward(trainer.folder, trainer.config.mopd.identity, step, metrics)
        trainer.phase_runtime.recorder.event("shared_reward_idle", "VERIFIED", step=step, workers=offload)
    return result
