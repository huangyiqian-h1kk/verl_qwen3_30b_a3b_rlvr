"""Adapter for the pinned verl ActorRolloutRefWorker and Megatron backend.

The native TensorDict dispatch, loss, dynamic packing, gradient reduction,
Adam step, LR and offload are retained. Only the Direct actor's train_batch
is intercepted, and only for the duration of one synchronous actor RPC.
"""
from __future__ import annotations

from contextlib import contextmanager
import math
import random
import time

import psutil
import torch
import torch.distributed as dist

from .gradients import (
    BATCH, DOMAINS, Merge, bank, blocks, inventory, reinforce_loss, require,
    shards_for, snapshot, squared_norm, sum_world,
)
from .probe import AdamCheck, RNG, calibration, check_gradient_noise
from .scale_engine import p01_active, h35_active

PREFIX = "actor/direct/"
GIB = 1024 ** 3


def dp_order(codes, lengths, step):
    """Distribute odd quotas across DP2. Split the diagnostic folds per rank.

    The final unpaired (shortest) row of each odd domain goes to alternating
    ranks. As the batch is even, the two RPC shards have equal cardinality.
    """
    require(len(lengths) == len(codes) and len(codes) % 2 == 0 and
            set(codes) == set(range(len(DOMAINS))) and all(0 < n <= 65536 for n in lengths),
            "invalid four-domain DP batch")
    rng = random.Random(42 + step)
    rows, folds = [[], []], [-1] * len(codes)
    for code in range(len(DOMAINS)):
        ids = sorted((i for i, c in enumerate(codes) if c == code), key=lambda i: -lengths[i])
        require(len(ids) >= 4, "too few examples for two nonempty folds on both ranks")
        local, loads = [[], []], [0, 0]
        for i in range(0, len(ids) - 1, 2):
            rank = int(loads[0] > loads[1])
            for dest, idx in ((rank, ids[i]), (1-rank, ids[i+1])):
                local[dest].append(idx)
                loads[dest] += lengths[idx]
        if len(ids) % 2:
            local[int(len(rows[0]) > len(rows[1]))].append(ids[-1])
        for r in range(2):
            rows[r].extend(local[r])
            rng.shuffle(local[r])
            for n, idx in enumerate(local[r]):
                folds[idx] = (n+r) % 2
    require(len(rows[0]) == len(rows[1]) and min(folds) == 0, "unbalanced DP split")
    return rows[0] + rows[1], folds


def prepare_batch(batch, rewards, *, step, probe, aligned_probe=False):
    """Attach aligned verifier scores to the actor only, after rollout and old LP."""
    require(type(aligned_probe) is bool and (not aligned_probe or (probe is True and step == 2))
            and "di_aligned_probe" not in batch.batch, "invalid or stale aligned probe")
    domains = batch.non_tensor_batch["data_source"]
    scores = torch.as_tensor(rewards, dtype=torch.float32).detach()
    require(len(domains) == BATCH and scores.shape == (BATCH,) and type(step) is int
            and 1 <= step <= (2 if probe else 200) and torch.isfinite(scores).all().item()
            and (scores >= 0).all().item() and (scores <= 1).all().item(),
            "invalid step or verifier scores")
    if "influence_reward" in batch.batch:
        require(torch.equal(batch.batch["influence_reward"].float().cpu(), scores.cpu()),
                "replaced verifier scores")
    codes = [DOMAINS.index(d) for d in domains]
    lengths = batch.batch["attention_mask"].sum(-1).tolist()
    order, folds = dp_order(codes, lengths, step)
    batch.batch["influence_reward"] = scores
    if p01_active(step):
        from .p01_rollout import attach_rows
        from .p01_grad_math import stratified
        require(not probe and not aligned_probe, "unexpected probe on isolated diagnostic trajectory")
        attach_rows(batch, step)
        extra = batch.non_tensor_batch["extra_info"]
        folds = stratified(codes, [x["source"] for x in extra], [x["sample_id"] for x in extra], 42+step)
        from .p01_rollout import _h35
        if _h35():
            from .h35_math import nested_folds
            require(step == 11 and "di_h35" not in batch.batch, "unexpected H35 batch")
            leaves = nested_folds(codes, [x["source"] for x in extra], [x["sample_id"] for x in extra], folds)
            batch.batch["di_h35"] = torch.tensor(leaves, dtype=torch.long)
    batch.batch["di_domain"] = torch.tensor(codes, dtype=torch.long)
    batch.batch["di_fold"] = torch.tensor(folds, dtype=torch.long)
    batch.batch["di_step"] = torch.full((BATCH,), step, dtype=torch.long)
    batch.batch["di_probe"] = torch.full((BATCH,), bool(probe), dtype=torch.bool)
    if aligned_probe:
        batch.batch["di_aligned_probe"] = torch.ones(BATCH, dtype=torch.bool)
    batch.reorder(torch.tensor(order, dtype=torch.long))


def read_result(result):
    """Decode numeric metrics only after verl has returned from a successful RPC."""
    values = {}
    for key, item in result.meta_info["metrics"].items():
        if not key.startswith(PREFIX):
            continue
        if isinstance(item, (list, tuple)):
            require(len(item) == 1, "more than one actor update")
            item = item[0]
        require(math.isfinite(float(item)), f"invalid diagnostic {key}")
        values[key[len(PREFIX):]] = float(item)
    measurement = h35_active(int(values.get("step", 0)))
    require(values.get("optimizer_steps") == values.get("scheduler_steps") == int(not measurement)
            and values.get("h35_no_update", 0) == int(measurement)
            and values.get("world_size") == 8 and values.get("verified") == 1,
            "missing eight-rank optimizer receipt")
    primed = values["probe"] and values["step"] == 1
    influences = None if primed else {d: values["influence_" + d] for d in DOMAINS}
    if values["probe"] and not primed:
        require(values["step"] == 2 and values["probe_tau"] > 0 and values["adam_verified"] == 1,
                "probe receipt incomplete")
    return dict(status="PRIMED" if primed else "PASS", influence=influences,
                probe_tau=values.get("probe_tau"), metrics=values)


@contextmanager
def _override(instance, **methods):
    """Replace methods on one engine instance without modifying upstream classes."""
    require(all(key not in vars(instance) and callable(getattr(instance, key))
                for key in methods), "conflicting engine hooks")
    try:
        for key, value in methods.items():
            setattr(instance, key, value)
        yield
    finally:
        for key in methods:
            delattr(instance, key)


class Timings:
    def __init__(self):
        self.stats = {}

    @contextmanager
    def phase(self, name):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        yield
        torch.cuda.synchronize()
        free, total = torch.cuda.mem_get_info()
        self.stats[name] = [time.monotonic() - start, torch.cuda.max_memory_allocated()/GIB,
                            torch.cuda.max_memory_reserved()/GIB, (total-free)/GIB,
                            psutil.Process().memory_info().rss/GIB, psutil.virtual_memory().used/GIB]
        if dist.get_rank() == 0:
            print(f"[direct] {name} {self.stats[name][0]:.2f}s "
                  f"allocated peak {self.stats[name][1]:.2f} GiB", flush=True)

    def reduce(self):
        local = torch.tensor(list(self.stats.values()), device="cuda", dtype=torch.float64)
        gathered = [torch.empty_like(local) for _ in range(dist.get_world_size())]
        dist.all_gather(gathered, local)
        peak, ranks = torch.stack(gathered).max(0)
        result = {}
        for stage, metrics, owners in zip(self.stats, peak.tolist(), ranks.tolist(), strict=True):
            for name, value in zip(("seconds", "peak_allocated_gib", "peak_reserved_gib",
                                    "end_used_gib", "rss_gib", "host_used_gib"), metrics, strict=True):
                result[stage + "_" + name] = value
            result[stage + "_peak_allocated_rank"] = owners[1]
        return result


def _select(data, mask):
    from verl.utils import tensordict_utils as tu
    return tu.index_select_tensor_dict(data, mask.nonzero(as_tuple=True)[0])


def _draw(data, dp_group, fold=None):
    from verl.utils import tensordict_utils as tu
    if fold is not None:
        data = _select(data, data["di_fold"] == fold)
    ids = data["di_domain"]
    counts = torch.bincount(ids, minlength=len(DOMAINS)).to("cuda")
    # Agree before entering the native packing collectives.
    local_min = counts.min().clone()
    dist.all_reduce(local_min, op=dist.ReduceOp.MIN, group=dp_group)
    dist.all_reduce(counts, group=dp_group)
    counts = counts.tolist()
    require(local_min.item() > 0 and len(counts) == len(DOMAINS)
            and (fold is not None or sum(counts) == BATCH), "invalid local/global domain counts")
    data["di_count"] = torch.tensor(counts, device=ids.device)[ids]
    tu.assign_non_tensor(data, global_batch_size=sum(counts))
    return data, counts


def _append_output(target, output):
    """Preserve verl's microbatch metrics, including Metric(SUM) values."""
    if output:
        target["loss"].extend(output["loss"])
        for key, items in output["metrics"].items():
            if key not in target["metrics"]:
                target["metrics"][key] = items
            else:
                target["metrics"][key].extend(items)


def _memory_guard(shards, probe):
    # Three parked Adam tensors + h + merged. Prefer keeping both comparison
    # snapshots on the host if all seven fit. The Adam check needs four.
    host = torch.tensor(sum(s.n for s in shards)*4, dtype=torch.int64, device="cuda")
    all_ranks = int(sum_world(host).item())
    available = torch.tensor(psutil.virtual_memory().available, dtype=torch.int64, device="cuda")
    dist.all_reduce(available, op=dist.ReduceOp.MIN)
    gpu_refs = probe and available.item() < all_ranks * 7 + 48 * GIB
    banks = (5 if gpu_refs else 7) if probe else 2
    reserve = all_ranks * banks + 48 * GIB
    require(available.item() >= reserve, f"host RAM {available.item()} below {reserve} bytes")
    result = dict(bank_bytes_per_node=all_ranks, host_available_gib=available.item()/GIB)
    if probe:
        result.update(probe_gpu_references=int(gpu_refs), probe_host_banks=banks)
    return result


def _reference_guard(native, delayed_peak_gib):
    # After parking Adam, budget BOTH local FP32 references, another backward
    # as large as the full delayed pass, plus 8 GiB for scheduling variation.
    # Shard sizes and competing processes can differ across pipeline ranks.
    torch.cuda.empty_cache()
    free, _ = torch.cuda.mem_get_info()
    transient = max(0, int(delayed_peak_gib * GIB) - torch.cuda.memory_allocated())
    required = 2 * native.numel() * native.element_size() + transient + 8 * GIB
    margin = torch.tensor(free - required, dtype=torch.int64, device="cuda")
    dist.all_reduce(margin, op=dist.ReduceOp.MIN)
    require(margin.item() >= 0, f"insufficient GPU space for probe references, margin {margin.item()} bytes")
    return margin.item() / GIB


class ActorUpdate:
    def __init__(self, engine, step, probe, *, aligned_probe=False):
        require(not aligned_probe or (probe and step == 2), "aligned reference outside calibration")
        self.engine, self.step, self.probe = engine, step, probe
        self.priming = probe and step == 1
        self.move = engine.to
        self.native_train = engine.train_batch
        self.advance = engine.lr_scheduler_step
        self.apply = engine.optimizer_step
        self.clock = Timings()
        self.details = dict(step=step, probe=int(probe), optimizer_steps=0, scheduler_steps=0,
                            world_size=dist.get_world_size())
        if aligned_probe:
            self.details["aligned_probe"] = 1
        self.entered = False

    def move_tensors(self, device, model=True, optimizer=True, grad=True):
        if device != "cpu":
            require(not self.entered and model and optimizer and grad,
                    "unexpected parameter reload, would clear gradients")
            self.entered = True
            # For the diagnostic the native passes run before Adam offload.
            optimizer = self.probe
        with self.clock.phase("offload" if device == "cpu" else "load"):
            return self.move(device=device, model=model, optimizer=optimizer, grad=grad)

    def optimizer_step(self):
        require(not h35_active(self.details.get("step")), "H35 cannot apply an optimizer update")
        require(self.details["optimizer_steps"] == 0, "second Adam update")
        with self.clock.phase("adam"):
            norm = self.apply()
        self.details["optimizer_steps"] += 1
        return norm

    def scheduler_step(self):
        if h35_active(self.details.get("step")):
            require(self.details.get("h35_no_update") == 1, "H35 missing measurement")
            return None
        require(self.details["optimizer_steps"] == 1 and not self.details["scheduler_steps"],
                "unexpected LR scheduler call")
        lr = self.advance()
        require(math.isclose(float(lr), 1e-6, rel_tol=1e-6), "unexpected LR")
        self.details["scheduler_steps"] += 1
        return lr

    def _backward(self, data, fn):
        self.engine.optimizer_zero_grad()
        return self.engine.forward_backward_batch(data, loss_function=fn, forward_only=False)

    def _macro(self, data):
        # Separate domain calls keep each packed microbatch homogeneous.
        h = bank(self.shards)
        timed = getattr(self, "fast2_probe", False)
        if timed:
            self.fast2_timings = []
        for d in range(len(DOMAINS)):
            if timed:
                torch.cuda.synchronize()
                start = time.monotonic()
            self._backward(_select(data, data["di_domain"] == d), reinforce_loss)
            if timed:
                torch.cuda.synchronize()
                boundary = time.monotonic()
            for s, local, flat in blocks(self.shards):
                if d == 0:
                    h[flat].copy_(s.grad[local])
                else:
                    h[flat].add_(s.grad[local].cpu())
            if timed:
                torch.cuda.synchronize()
                self.fast2_timings.append(dict(
                    domain=DOMAINS[d], backward_s=boundary-start, host_merge_s=time.monotonic()-boundary,
                    cpu_threads=torch.get_num_threads(), allocated_gib=torch.cuda.memory_allocated()/GIB,
                    reserved_gib=torch.cuda.memory_reserved()/GIB,
                    retries=torch.cuda.memory_stats().get("num_alloc_retries", 0)))
        return h

    def _grouped(self, data, counts, tag, *, reward=True):
        before = RNG(self.tracker)
        if reward:
            with self.clock.phase(tag + "_reinforce"):
                h = self._macro(data)
                before.restore()
            require(before.same(), "reward backward changed RNG state")
        else:
            h = None
        merged = Merge(self.shards, counts, self.lr, reward=h)
        del h
        out = {"loss": [], "metrics": {}, "model_output": {}}
        for d, name in enumerate(DOMAINS):
            with self.clock.phase(tag + "_" + name):
                item = self._backward(_select(data, data["di_domain"] == d), self.loss)
                _append_output(out, item)
                del item
            with self.clock.phase(tag + "_" + name + "_combine"):
                merged.add(d)
        with self.clock.phase(tag + "_restore"):
            merged.restore()
        if tag == "direct":
            self.details.update(merged.metrics)
        return out, merged.influence

    def _native_reference(self, data):
        """Run ONE native backward. Only the calibration reference uses a domain-first packer."""
        if not self.details.get("aligned_probe"):
            self._backward(data, self.loss)
            return
        from .scale_packing import aligned
        with aligned(self.engine.forward_backward_batch) as calls:
            self._backward(data, self.loss)
        require(self.details.setdefault("aligned_microbatches", calls[0]) == calls[0],
                "native reference packing changed during calibration")

    def _full_probe(self, data, counts):
        initial = RNG(self.tracker)
        with self.clock.phase("native"):
            self._native_reference(data)
            native = snapshot(self.shards)
            native_norm = math.sqrt(squared_norm(self.shards)[0])
        native_state = RNG(self.tracker)
        initial.restore()
        with self.clock.phase("native_repeat"):
            self._native_reference(data)
            self.details["native_repeat_relative"] = squared_norm(self.shards, native)[1]
        require(native_state.same(), "native repeat RNG drift")
        initial.restore()
        with self.clock.phase("park_optimizer"):
            self.move("cpu", model=False, optimizer=True, grad=False)
        with self.clock.phase("delayed"):
            self._native_reference(data)
            self.details["delayed_relative"] = squared_norm(self.shards, native)[1]
        require(native_state.same(), "Adam movement changed RNG")
        refs_on_gpu = self.details["probe_gpu_references"]
        if refs_on_gpu:
            with self.clock.phase("probe_refs_in"):
                self.details["probe_ref_min_margin_gib"] = _reference_guard(
                    native, self.clock.stats["delayed"][1])
                native = native.to(self.shards[0].grad.device)
        initial.restore()
        self._grouped(data, counts, "grouped", reward=False)
        self.details["merged_relative"] = squared_norm(self.shards, native)[1]
        grouped = snapshot(self.shards, device=native.device)
        grouped_state = RNG(self.tracker)
        halves = []
        for side in (0, 1):
            initial.restore()
            half, sizes = _draw(data, self.engine.get_data_parallel_group(), fold=side)
            _, scores = self._grouped(half, sizes, f"half{side}")
            halves.append(scores)
            del half
        initial.restore()
        _, first = self._grouped(data, counts, "repeat")
        self.details["direct_vs_merged_relative"] = squared_norm(self.shards, grouped)[1]
        require(grouped_state.same(), "extra reward pass polluted training RNG")
        del grouped
        repeated = snapshot(self.shards, device=native.device)
        initial.restore()
        output, influence = self._grouped(data, counts, "direct")
        self.details["direct_repeat_relative"] = squared_norm(self.shards, repeated)[1]
        self.details["direct_relative"] = squared_norm(self.shards, native)[1]
        self.details["native_norm"] = native_norm
        del repeated
        require(grouped_state.same(), "influence replay RNG drift")
        self.details["rng_verified"] = 1
        self.details["gradient_tolerance"] = check_gradient_noise(self.details)
        self.details.update(calibration(first, influence, *halves))
        if refs_on_gpu:
            # Keep both reference lifetimes completely disjoint from Adam
            # reload. Its comparison later streams the host snapshot in blocks.
            with self.clock.phase("probe_refs_out"):
                native = native.cpu()
                torch.cuda.empty_cache()
        return output, influence, native

    def train(self, data, loss_function):
        from megatron.core.tensor_parallel.random import get_cuda_rng_tracker
        from verl.utils import tensordict_utils as tu

        require(self.entered and self.details["optimizer_steps"] == 0
                and len(data) == BATCH // 2 and tu.get(data, "global_batch_size") == BATCH
                and tu.get(data, "use_dynamic_bsz") and tu.get(data, "max_token_len_per_gpu") == 65536
                and self.engine.get_data_parallel_size() == 2
                and not self.engine.engine_config.dynamic_context_parallel
                and self.engine.tf_config.finalize_model_grads_func is not None,
                "wrong actor batch or engine setup")
        if self.priming:
            return self.native_train(data, loss_function)
        self.tracker = get_cuda_rng_tracker()
        self.loss = loss_function
        self.shards = shards_for(self.engine.optimizer)
        self.details.update(inventory(self.shards))
        self.details.update(_memory_guard(self.shards, self.probe))
        self.lr = float(self.engine.optimizer.param_groups[0]["lr"])
        require(math.isclose(self.lr, 1e-6, rel_tol=1e-6), "unexpected pre-update learning rate")
        data, counts = _draw(data, self.engine.get_data_parallel_group())
        self.details.update({"prompts_" + d: n for d, n in zip(DOMAINS, counts, strict=True)})
        if self.probe:
            output, influence, native = self._full_probe(data, counts)
        else:
            output, influence = self._grouped(data, counts, "direct")
        self.details.update({"influence_" + d: score for d, score in influence.items()})
        if h35_active(self.step):
            norm = self.details["h35_natural_norm"]
            require(not self.probe and norm > 0 and math.isfinite(norm), "invalid H35 gradient norm")
            self.details.update(preclip_norm=norm, h35_no_update=1)
            if self.engine.is_mp_src_rank_with_outputs():
                output["metrics"]["grad_norm"] = norm
            return output
        self.details["preclip_norm"] = math.sqrt(squared_norm(self.shards)[0])
        require(self.details["preclip_norm"] > 0, "empty merged gradient")
        # Reload *only* optimizer state. A model reload resets the grad storage.
        with self.clock.phase("load_optimizer"):
            self.move("cuda", model=False, optimizer=True, grad=False)
        if self.probe:
            compare = AdamCheck(self.shards, native, self.details["native_norm"])
        if p01_active(self.step):
            from .p01_grad_math import AdamProjection
            from .scale_reward import _reserve
            require(not self.probe and hasattr(self, "p01_reward"), "missing diagnostic gradient")
            _reserve(self, 3)  # Old FP32 master, first and second moments. h is already allocated.
            projection = AdamProjection(self.shards, self.p01_reward, self.details["preclip_norm"], self.step)
            del self.p01_reward
        norm = self.optimizer_step()
        require(math.isclose(float(norm), self.details["preclip_norm"], rel_tol=5e-4),
                f"optimizer and unique-shard grad norms disagree: {norm}, {self.details['preclip_norm']}")
        if p01_active(self.step):
            with self.clock.phase("p01_adam"):
                self.p01_adam = projection.measure()
            del projection
        if self.probe:
            with self.clock.phase("adam_check"):
                self.details.update(compare.check(self.details["gradient_tolerance"]))
                self.details["adam_verified"] = 1
        if self.engine.is_mp_src_rank_with_outputs():
            output["metrics"]["grad_norm"] = norm
        return output

    def run(self, call, data):
        require(self.engine.is_optimizer_offload_enabled and self.engine.is_param_offload_enabled
                and dist.get_world_size() == 8, "requires actor-only world of eight offloaded ranks")
        with _override(self.engine, to=self.move_tensors, train_batch=self.train,
                       optimizer_step=self.optimizer_step, lr_scheduler_step=self.scheduler_step):
            output = call(data)
        measurement = h35_active(self.step)
        require(self.details["optimizer_steps"] == self.details["scheduler_steps"] == int(not measurement)
                and self.details.get("h35_no_update", 0) == int(measurement),
                "missing optimizer or LR step")
        self.details.update(self.clock.reduce())
        self.details["verified"] = 1
        if p01_active(self.step) and not measurement:
            from .p01_grad import finish
            finish(self, self.p01_adam)
        if output is not None:
            from verl.utils import tensordict_utils as tu
            metrics = tu.get(output, "metrics")
            tu.assign_non_tensor_data(output, "metrics",
                                      {**metrics, **{"direct/" + k: v for k, v in self.details.items()}})
        return output


def install_worker(runner):
    """Replace only Direct's actor role, before Ray constructs its fused workers."""
    import ray
    from verl.single_controller.base.decorator import make_nd_compute_dataproto_dispatch_fn, register
    from verl.trainer.ppo.ray_trainer import Role
    from verl.workers.engine_workers import ActorRolloutRefWorker

    class DirectWorker(ActorRolloutRefWorker):
        @register(dispatch_mode=make_nd_compute_dataproto_dispatch_fn(mesh_name="actor"))
        def update_actor(self, data):
            step = int(data["di_step"][0])
            probe = bool(data["di_probe"][0])
            require("di_aligned_probe" not in data and (data["di_step"] == step).all().item()
                    and (data["di_probe"] == probe).all().item()
                    and not self.enable_routing_replay, "mixed steps or unsupported routing mode")
            return ActorUpdate(self.actor.engine, step, probe).run(super().update_actor, data)

    require(Role.ActorRollout in runner.role_worker_mapping
            and Role.ActorRolloutRef not in runner.role_worker_mapping, "unexpected actor role")
    runner.role_worker_mapping[Role.ActorRollout] = ray.remote(DirectWorker)
