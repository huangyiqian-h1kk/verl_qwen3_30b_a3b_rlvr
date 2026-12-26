"""Isolated MOPD cost actors. Only the original eight ranks may update Adam.

The probe commits the native gradient once per draw, regardless of execution
order. In split mode, two identical TP/EP/DP worlds run complementary *whole*
microbatches. Each world retains the original global denominator. The peer
returns only its unscaled distributed-optimizer shards, never an Adam state.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import math
import struct
import time

import torch
import torch.distributed as dist

from . import engine, scale_engine as wire, scale_packing, scale_reward as sr
from .gradients import BATCH, DOMAINS, bank, blocks, inventory, require, shards_for, snapshot, squared_norm, sum_world
from .probe import RNG

PEER = ("dual_probe", "split")
PROBES = ("single_probe", "dual_probe")


def schedule(c, mode):
    case = c.get("cost_case")
    valid = {"single": ("single_probe",), "dual": ("dual_probe",),
             "vanilla": ("native", "split"), "d3": ("native", "split")}
    start, limit = c.segment_start, c.segment_limit
    require(mode in valid.get(case, ()) and mode == c.cost_method
            and type(start) is type(limit) is int and 170 <= start < limit
            and start == c.get("cost_resume_step", 170)
            and bool(c.get("cost_resume_folder")) == (start > 170)
            and limit == (174 if mode in PROBES else 180)
            and c.get("scale_nodes", 1) == (1 if case == "single" else 2)
            and not any(c.get(k) for k in ("optimized_dual", "dual_training", "three_spot",
                                           "validation_only", "dual_recovery")),
            "invalid cost-only schedule")
    return mode, start, limit


def partition(weights):
    """Deterministic LPT on paired DP loads, preserving order within each half."""
    require(len(weights) >= 2 and all(type(n) is int and n > 0 for n in weights),
            "invalid packed token loads")
    group, loads = [None] * len(weights), [0, 0]
    for i in sorted(range(len(weights)), key=lambda k: -weights[k]):
        side = int(loads[0] > loads[1])
        group[i] = side
        loads[side] += weights[i]
    return group, loads


def subset(parts, indices, owners, side):
    """Keep Megatron's exact parts. Rebase only the unused output permutation."""
    require(side in (0, 1) and len(parts) == len(indices) == len(owners)
            and set(owners) == {0, 1}, "invalid split")
    rows = [i for group in indices for i in group]
    require(sorted(rows) == list(range(len(rows))), "missing or duplicate local sample")
    keep = [j for j, owner in enumerate(owners) if owner == side]
    selected = [parts[j] for j in keep]
    ids = [indices[j] for j in keep]
    order = {i: n for n, i in enumerate(sorted(i for group in ids for i in group))}
    return selected, [[order[i] for i in group] for group in ids]


@contextmanager
def packing(actor, side=None):
    """One domain-first packer for all paths. Partition after the real packer."""
    from verl.workers.engine.megatron import transformer_impl as impl
    from verl.utils import tensordict_utils as tu
    original = impl.prepare_micro_batches
    require(actor.engine.forward_backward_batch.__func__.__globals__.get("prepare_micro_batches") is original,
            "unexpected Megatron packer")
    calls = []

    def pack(data, **kwargs):
        require(not calls and kwargs["same_micro_num_in_dp"] is True
                and kwargs.get("num_batches_divided_by") is None, "unexpected packing call")
        parts, ids = scale_packing.regroup(data, original, engine._select, **kwargs)
        require(all(tu.get(part, "global_batch_size") == BATCH for part in parts),
                "microbatch lost the global denominator")
        layout = json.dumps(ids, separators=(",", ":")).encode()
        digest = hashlib.sha256(layout).digest()
        require(getattr(actor, "plan_digest", digest) == digest, "replay changed packing")
        actor.plan_digest = digest
        calls.append(len(parts))
        if side is None:
            return parts, ids
        lengths = data["input_ids"].offsets().diff().tolist()
        weights = torch.tensor([sum(lengths[i] for i in group) for group in ids],
                               device="cuda", dtype=torch.int64)
        dist.all_reduce(weights, group=kwargs["dp_group"])
        owners, totals = partition(weights.tolist())
        wire.check_layout(actor.sock, hashlib.sha256(digest + bytes(owners)).digest())
        actor.details.update(cost_packs_primary=owners.count(0), cost_packs_peer=owners.count(1),
                             cost_tokens_primary=totals[0], cost_tokens_peer=totals[1])
        return subset(parts, ids, owners, side)

    impl.prepare_micro_batches = pack
    try:
        yield
    finally:
        impl.prepare_micro_batches = original
    require(len(calls) == 1 and calls[0] > 0, "packed backward never ran")


def _total_bytes(n):
    return int(sum_world(torch.tensor(n, device="cuda", dtype=torch.int64)).item())


@torch.no_grad()
def add_shards(shards, other, *, restore=False):
    """No DP reduction or averaging here. Both halves already used B=2048."""
    require(other.numel() == sum(s.n for s in shards) and other.dtype == torch.float32,
            "bad peer gradient")
    for s, local, flat in blocks(shards):
        live = s.grad[local]
        if restore:
            live.copy_(other[flat])
        else:
            live.add_(other[flat].to(live.device))


def _loss_total(output):
    # The pinned MOPD objective uses no task rewards. Its entire actor loss is
    # the sum of the distillation losses. Non-output pipeline ranks emit {}.
    return float(sum(output.get("loss", ())))


def _combine_loss(output, peer_loss):
    from verl.utils.metric import Metric, AggregationType
    require(math.isfinite(peer_loss), "invalid peer loss")
    if output:
        total = _loss_total(output) + peer_loss
        output["loss"] = [total]
        # Never publish local clip fractions or extrema as global statistics.
        output["metrics"] = {"distillation/loss": Metric(AggregationType.SUM, total)}
    return output


class Peer(sr.Reward):
    """The second group executes only the native MOPD loss and cannot optimize."""
    def train(self, data, loss_function):
        from verl.utils import tensordict_utils as tu
        require(self.entered and not self.called and len(data) == BATCH // 2
                and tu.get(data, "global_batch_size") == BATCH and tu.get(data, "use_dynamic_bsz")
                and tu.get(data, "max_token_len_per_gpu") == 65536
                and self.engine.get_data_parallel_size() == 2
                and not self.engine.engine_config.dynamic_context_parallel
                and self.engine.tf_config.finalize_model_grads_func is not None, "wrong peer engine")
        self.called = True
        self.shards = shards_for(self.engine.optimizer)
        self.details.update(inventory(self.shards))
        data, _ = engine._draw(data, self.engine.get_data_parallel_group())
        self.weight_bytes = sr._sync(self, data, self.sock, False, cost=True)
        dist.barrier()
        wire.wait_for_signal(self.sock)
        with self.clock.phase("peer_backward"):
            start = time.monotonic()
            with packing(self, 1):
                out = engine.ActorUpdate._backward(self, data, loss_function)
            torch.cuda.synchronize()
            end = time.monotonic()
        wire.send_timing(self.sock, start, end, self.clock.stats["peer_backward"][1])
        self.sock.sendall(struct.pack("!d", _loss_total(out)))
        # Borrow the existing no-update/offload RPC receipt, rename its field
        # before returning it. No REINFORCE objective runs in this worker.
        self.reward_bytes = wire.transfer(self.sock, (s.grad for s in self.shards), True)
        return out


def tolerance(repeat):
    require(math.isfinite(repeat) and 0 <= repeat <= .035, f"unstable native repeat: {repeat}")
    return min(.10, max(.025, 5 * repeat))


class Replay:
    """Restore registered model buffers and RNG. No parameter or Adam copies."""
    def __init__(self, actor):
        self.initial = RNG(actor.tracker)
        self.model = actor.engine.module
        self.buffers = {k: v.detach().to("cpu", copy=True) for k, v in self._buffers().items()}

    def _buffers(self):
        return {(i, name): value for i, module in enumerate(self.model)
                for name, value in module.named_buffers()}

    @torch.no_grad()
    def restore(self):
        current = self._buffers()
        require(current.keys() == self.buffers.keys(), "registered buffers changed during replay")
        for key, value in current.items():
            value.copy_(self.buffers[key])
        self.initial.restore()
        require(self.initial.same(), "RNG restore failed")


class Primary(engine.ActorUpdate):
    def __init__(self, actor, step, mode, sock=None):
        super().__init__(actor, step, False)
        self.mode, self.sock = mode, sock

    def native(self, data):
        with packing(self):
            return self._backward(data, self.loss)

    def split(self, data):
        with self.clock.phase("cost_sync"):
            self.details["cost_split_weight_bytes"] = sr._sync(self, data, self.sock, True, cost=True)
        dist.barrier()
        sync = wire.start_reward(self.sock)
        with self.clock.phase("cost_primary_backward"):
            start = time.monotonic()
            with packing(self, 0):
                out = self._backward(data, self.loss)
            torch.cuda.synchronize()
            end = time.monotonic()
        with self.clock.phase("cost_wait"):
            times = wire.get_timing(self.sock, sync, start, end)
            self.details.update(cost_split_peer_seconds=times["scale_reward_seconds"],
                                cost_split_overlap_seconds=times["scale_overlap_seconds"],
                                cost_split_clock_error=times["scale_clock_uncertainty"],
                                cost_split_peer_peak_gib=times["scale_reward_peak_gib"])
            peer_loss, = struct.unpack("!d", wire.recv(self.sock, 8))
        with self.clock.phase("cost_receive"):
            remote = bank(self.shards)
            n = wire.transfer(self.sock, [remote], False)
            size = _total_bytes(n)
            require(size == self.details["bank_bytes_per_node"], "incomplete peer gradient")
            self.details["cost_split_grad_bytes"] = size
        with self.clock.phase("cost_add"):
            add_shards(self.shards, remote)
        return _combine_loss(out, peer_loss)

    def measure(self, name, call):
        dist.barrier()
        torch.cuda.synchronize()
        start = time.monotonic()
        out = call()
        torch.cuda.synchronize()
        elapsed = torch.tensor(time.monotonic() - start, device=self.shards[0].grad.device,
                               dtype=torch.float64)
        dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
        self.details[f"cost_{name}_seconds"] = elapsed.item()
        return out

    def _grouped(self, data, counts, tag, *, reward=True):
        require(tag == "direct" and reward, "unexpected nested cost update")
        if self.mode not in PROBES:
            return self.measure(self.mode, lambda: getattr(self, self.mode)(data)), {}
        # One host copy of the native shards, plus the live algorithm banks.
        sr._reserve(self, 3 if self.mode == "single_probe" else 2)
        state = Replay(self)
        controls = ["grouped", "serial"] if self.mode == "single_probe" else ["split"]
        order = ["native", *controls]
        if self.step == 171:
            order.insert(1, "native_repeat")
        elif self.step != 172:
            if self.mode == "single_probe":
                if self.step == 174:
                    controls.reverse()
                order = [controls[0], "native", controls[1]]
            elif self.step % 2:
                order.reverse()
        self.details.update({f"cost_order_{name}": i for i, name in enumerate(order)})
        held, reference, influence, errors = None, None, {}, {}
        for name in order:
            state.restore()
            if name.startswith("native"):
                with self.clock.phase("path_" + name):
                    out = self.measure(name, lambda: self.native(data))
            elif name == "split":
                out = self.measure(name, lambda: self.split(data))
            else:
                grouped = super()._grouped
                out, scores = self.measure(name, lambda: grouped(data, counts, name, reward=name == "serial"))
                if name == "serial":
                    influence = scores
            if name == "native":
                native = out
                committed_state = Replay(self)
                if held is not None:
                    errors[held_name] = squared_norm(self.shards, held)[1]
                    held = None
                if order[-1] != "native":
                    reference = snapshot(self.shards)
            elif reference is not None:
                errors[name] = squared_norm(self.shards, reference)[1]
            else:
                require(held is None, "more than one preceding path")
                held, held_name = snapshot(self.shards), name
            del out
        require(set(errors) == set(order) - {"native"}, "missing gradient comparison")
        if self.step == 171:
            self.details["cost_tolerance"] = tolerance(errors["native_repeat"])
        else:
            self.details["cost_tolerance"] = self.engine.cost_tolerance
        for name, error in errors.items():
            self.details[f"cost_{name}_relative"] = error
            require(math.isfinite(error) and 0 <= error <= self.details["cost_tolerance"],
                    f"cost {name} pre-clip gradient mismatch: {error} > {self.details['cost_tolerance']}")
        self.engine.cost_tolerance = self.details["cost_tolerance"]
        if order[-1] != "native":
            add_shards(self.shards, reference, restore=True)
            committed_state.restore()
        return native, influence


def resume_tolerance(config, mode):
    """Reuse the original step 171 repeatability threshold on all eight ranks."""
    from pathlib import Path
    from d4_teachers.common import read
    _, start, _ = schedule(config, mode)
    if start == 170 or mode not in PROBES:
        return None
    receipt = read(Path(config.cost_resume_folder) / "update_171.json")
    require(receipt["identity"] == config.identity and receipt["step"] == 171
            and receipt["method"] == mode and receipt["case"] == config.cost_case,
            "wrong cost calibration receipt")
    metrics = receipt["metrics"]
    expected = tolerance(metrics[engine.PREFIX + "cost_native_repeat_relative"])
    require(metrics[engine.PREFIX + "cost_tolerance"] == expected, "changed cost calibration")
    return expected


def install_worker(runner, mode, config=None):
    import ray
    from verl.single_controller.base.decorator import Dispatch, make_nd_compute_dataproto_dispatch_fn, register
    from verl.trainer.ppo.ray_trainer import Role
    from verl.workers.engine_workers import ActorRolloutRefWorker

    if config is None:
        start, stop, threshold = 170, 174 if mode in PROBES else 180, None
    else:
        _, start, stop = schedule(config, mode)
        threshold = resume_tolerance(config, mode)

    class PrimaryWorker(ActorRolloutRefWorker):
        @register(dispatch_mode=Dispatch.ONE_TO_ALL)
        def open_cost_channel(self, step, spec):
            require(mode in PEER and spec == (mode, start, stop), "unexpected peer")
            sr._begin(self, spec, step)
            self.scale_listener, self.scale_endpoint = wire.listen(
                ray.util.get_node_ip_address(), step, dist.get_rank())
            return self.scale_endpoint

        @register(dispatch_mode=make_nd_compute_dataproto_dispatch_fn(mesh_name="actor"))
        def update_actor(self, data):
            step = int(data["di_step"][0])
            require(step == getattr(self, "scale_done", start) + 1
                    and start < step <= stop
                    and (data["di_step"] == step).all().item() and not data["di_probe"].any().item()
                    and ("influence_reward" in data) == (mode == "single_probe")
                    and not self.enable_routing_replay, "unexpected cost step")
            if step == start + 1 and threshold is not None:
                self.actor.engine.cost_tolerance = threshold
            if mode in PEER:
                sr._step(data, self)
                with self.scale_listener as listener:
                    del self.scale_listener
                    with wire.channel(self.scale_endpoint, step, dist.get_rank(), listener) as sock:
                        out = Primary(self.actor.engine, step, mode, sock).run(super().update_actor, data)
                del self.scale_endpoint
            else:
                out = Primary(self.actor.engine, step, mode).run(super().update_actor, data)
            self.scale_done = step
            return out

    require(mode in (*PROBES, "native", "split") and Role.ActorRollout in runner.role_worker_mapping
            and Role.ActorRolloutRef not in runner.role_worker_mapping, "unexpected cost actor")
    runner.role_worker_mapping[Role.ActorRollout] = ray.remote(PrimaryWorker)


def peer_class(mode):
    import ray
    from verl.single_controller.base.decorator import Dispatch, make_nd_compute_dataproto_dispatch_fn, register
    from verl.workers.engine_workers import ActorRolloutRefWorker

    dispatch = make_nd_compute_dataproto_dispatch_fn(mesh_name="actor")
    dispatch["collect_fn"] = lambda wg, refs: refs

    class PeerWorker(ActorRolloutRefWorker):
        @register(dispatch_mode=Dispatch.ONE_TO_ALL)
        def prepare_shared_reward(self):
            torch.set_num_threads(1)
            return sr._parked(self.actor.engine)

        @register(dispatch_mode=Dispatch.ONE_TO_ALL)
        def pair_cost(self, endpoints, spec):
            rank = dist.get_rank()
            require(mode in PEER and spec[0] == mode and len(endpoints) == 8 and endpoints[rank][1] == rank,
                    "incorrect peer")
            sr._begin(self, spec, endpoints[rank][0])
            self.scale_endpoint = endpoints[rank]

        @register(dispatch_mode=dispatch, blocking=False)
        def cost_backward(self, data):
            step = sr._step(data, self)
            require("influence_reward" not in data, "unexpected verifier in MOPD peer")
            torch.set_num_threads(1)
            with wire.channel(self.scale_endpoint, step, dist.get_rank()) as sock:
                peer = Peer(self.actor.engine, step, sock)
                row = peer.backward_only(super().update_actor, data)
                row["grad_bytes"] = row.pop("reward_bytes")
                row["offload"] = sr._parked(self.actor.engine)
                row["timings"] = peer.clock.reduce()
                row.update(peer.details)
            self.scale_done = step
            del self.scale_endpoint
            return row

    return ray.remote(PeerWorker)


def init_replica(trainer, mode):
    schedule(trainer.config.mopd, mode)
    if mode in PEER:
        sr.init_replica(trainer, cost_mode=mode)


def prepare(batch, step, mode, rewards):
    require(("influence_reward" in batch.batch) == (mode == "single_probe")
            and (rewards is not None) == (mode == "single_probe")
            and (batch.batch["token_level_rewards"] == 0).all().item(), "unexpected reward channel")
    if mode == "single_probe":
        engine.prepare_batch(batch, rewards, step=step, probe=False)
        return
    codes = [DOMAINS.index(d) for d in batch.non_tensor_batch["data_source"]]
    require(len(codes) == BATCH, "changed cost batch")
    order, _ = engine.dp_order(codes, batch.batch["attention_mask"].sum(-1).tolist(), step)
    batch.batch["di_domain"] = torch.tensor(codes, dtype=torch.long)
    batch.batch["di_step"] = torch.full((BATCH,), step, dtype=torch.long)
    batch.batch["di_probe"] = torch.zeros(BATCH, dtype=torch.bool)
    batch.reorder(torch.tensor(order, dtype=torch.long))


def verify(metrics, step, mode, rows=None):
    raw = {}
    for key, value in metrics.items():
        if key.startswith(engine.PREFIX):
            if isinstance(value, (list, tuple)):
                require(len(value) == 1, "multiple updates")
                value = value[0]
            require(math.isfinite(float(value)), f"invalid metric {key}")
            metrics[key] = raw[key[len(engine.PREFIX):]] = float(value)
    require(raw["step"] == step and raw["verified"] == raw["optimizer_steps"] == raw["scheduler_steps"] == 1
            and raw["world_size"] == 8 and raw["preclip_norm"] > 0 and raw["probe"] == 0
            and sum(raw["prompts_" + d] for d in DOMAINS) == BATCH, "incomplete cost actor receipt")
    paths = {mode}
    if mode in PROBES:
        paths = {"native", "split"} if mode == "dual_probe" else {"native", "serial", "grouped"}
        bound = raw["cost_tolerance"]
        if step == 171:
            paths.add("native_repeat")
            require(bound == tolerance(raw["cost_native_repeat_relative"]), "incorrect calibration")
        require(.025 <= bound <= .10 and all(0 <= raw[f"cost_{name}_relative"] <= bound
                                            for name in paths - {"native"}), "gradient check failed")
    require(all(raw[f"cost_{name}_seconds"] > 0 for name in paths), "missing cost timings")
    require(all(("influence_" + d in raw) == (mode == "single_probe") for d in DOMAINS),
            "unexpected influence signal")
    if mode not in PEER:
        require(rows is None, "unexpected peer receipt")
        return
    require(rows and len(rows) == 8 and sorted(r["rank"] for r in rows) == list(range(8))
            and all(r["optimizer_steps"] == r["scheduler_steps"] == 0 and r["step"] == step
                    and r["weight_bytes"] == raw["cost_split_weight_bytes"] > 0
                    and all(r[k] == raw[k] > 0 for k in ("cost_packs_primary", "cost_packs_peer",
                                                         "cost_tokens_primary", "cost_tokens_peer"))
                    for r in rows)
            and raw["cost_split_overlap_seconds"] > 0
            and sum(r["grad_bytes"] for r in rows) == raw["cost_split_grad_bytes"] == raw["bank_bytes_per_node"],
            "unverified or stale second group")
    sr._check_parked([r["offload"] for r in rows])
    metrics.update({engine.PREFIX + "cost_peer_" + k: v for k, v in rows[0]["timings"].items()})


def update(trainer, batch, mode, rewards=None):
    import ray
    from verl.trainer.ppo.ray_trainer import RayPPOTrainer
    spec = schedule(trainer.config.mopd, mode)
    step = trainer.global_steps
    require(spec[1] < step <= spec[2], "unexpected cost step")
    prepare(batch, step, mode, rewards)
    rows = None
    if mode not in PEER:
        result = RayPPOTrainer._update_actor(trainer, batch)
    else:
        trainer.phase_runtime.assert_training_ready()
        require(trainer.checkpoint_manager.student_asleep, "active rollout before peer update")
        actor, replica = trainer.actor_rollout_wg, trainer.reward_replica_wg
        endpoints = actor.open_cost_channel(step, spec)
        require(len(endpoints) == 8 and [e[:2] for e in endpoints] == [(step, i) for i in range(8)],
                "invalid rank pairing")
        replica.pair_cost(tuple(endpoints), spec)

        class Pair:
            def update_actor(self, data):
                self.pending = replica.cost_backward(data)
                return actor.update_actor(data)

        proxy = Pair()
        trainer.actor_rollout_wg = proxy
        try:
            result = RayPPOTrainer._update_actor(trainer, batch)
        finally:
            trainer.actor_rollout_wg = actor
        rows = ray.get(proxy.pending, timeout=300)
        trainer.phase_runtime.assert_training_ready()
    metrics = result.meta_info["metrics"]
    verify(metrics, step, mode, rows)
    if rows:
        trainer.phase_runtime.recorder.event("cost_peer_idle", "VERIFIED", step=step, workers=rows)
    return metrics
