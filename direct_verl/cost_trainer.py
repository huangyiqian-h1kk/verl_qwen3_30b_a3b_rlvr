"""Isolated cost-only Ray driver using the pinned native verl fit loop."""
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import ray
import torch
from omegaconf import OmegaConf
from verl import DataProto
from verl.trainer.main_ppo_v0 import BaseTaskRunner
from verl.trainer.ppo.utils import create_rl_dataset
from verl.utils.config import omega_conf_to_dataclass, validate_config
from verl.utils.dataset.rl_dataset import collate_fn

from d3_verl.sampler import BATCH, DOMAINS, domain_kl
from d4_mopd import checkpoints, phase_runtime
from d4_mopd.integration import MOPDTrainer, check_batch, plain
from d4_teachers.common import digest, need, now, read, write
from .cost_sampler import CostSampler, PROBES, START
from . import cost_checkpoint as recovery


class Boundary(Exception):
    """The next real batch is ready, before any of its responses are generated."""


def guard(config, folder):
    c, t = config.mopd, config.trainer
    probe = c.cost_case in PROBES
    need(c.cost_case in (*PROBES, "vanilla", "d3") and START <= c.segment_start < c.segment_limit
         and c.segment_start == c.get("cost_resume_step", START)
         and bool(c.get("cost_resume_folder")) == (c.segment_start > START)
         and c.segment_limit == START + (4 if probe else 10)
         and not c.qualification and c.test_checkpoint is None and not t.val_before_train
         and not t.val_only and t.save_freq <= 0 and t.test_freq <= 0
         and not t.del_local_ckpt_after_load and not t.get("rollout_data_dir")
         and t.total_training_steps == 200 and config.data.train_batch_size == BATCH
         and config.actor_rollout_ref.rollout.n == 1, "Unsafe cost-only run configuration")
    source = Path(c.cost_checkpoint).resolve(strict=True)
    root = Path(c.run_dir).resolve(strict=True)
    manifest = Path(c.manifest_path).resolve(strict=True)
    need(source.name == f"global_step_{START}" and source.is_absolute()
         and root != source and source not in root.parents and root not in source.parents
         and folder.resolve(strict=True).parent == root / "attempts"
         and Path(t.default_local_dir).resolve() == root / "checkpoints"
         and not any((root / "checkpoints").glob("*")) and not (root / "STOP").exists()
         and not (folder / "driver_done.json").exists() and not (folder / "resume.json").exists()
         and manifest.parent != root, "Expected a new private benchmark directory")


def summary(folder, c, windows, endpoint):
    probe = c.cost_case in PROBES
    nodes = 1 if c.cost_case == "single" else 2
    steps = list(range(START + 1 + int(probe), c.segment_limit + 1))
    need([w["step"] for w in windows] == list(range(START + 1, c.segment_limit + 1))
         and all((a.get("attempt") != b.get("attempt") and a.get("next_draw") == b.get("draw")
                  and b.get("resumed_from") == a["step"])
                 or (a.get("attempt") == b.get("attempt") and a["end_ns"] == b["start_ns"])
                 for a, b in zip(windows, windows[1:]))
         and all(w["end_ns"] - w["start_ns"] > w.get("excluded_save_ns", 0) >= 0 for w in windows)
         and endpoint["model_step"] == c.segment_limit + 1, "Incomplete timing boundaries")
    rows = [read(folder / f"update_{step}.json") for step in steps]
    need(all(row["identity"] == c.identity and row["step"] == step
             and row["optimizer_updates_per_rollout_batch"] == 1
             and sum(row["domains"][d]["prompts"] for d in DOMAINS) == BATCH
             for step, row in zip(steps, rows, strict=True)), "Missing complete benchmark update")
    # No subtraction of monotonic times across different hosts or processes.
    measured = windows[int(probe):]
    excluded = sum(w.get("excluded_save_ns", 0) for w in measured)
    seconds = (sum(w["end_ns"] - w["start_ns"] for w in measured) - excluded) / 1e9
    attempts = list(dict.fromkeys(w.get("attempt") for w in windows))
    tokens = sum(row["domains"][d]["response_tokens"] for row in rows for d in DOMAINS)
    hours = seconds * nodes / 3600
    need(tokens > 0 and seconds > 0, "Missing timing or generation evidence")
    paired = {}
    if probe:
        for name in (("native", "serial", "grouped") if nodes == 1 else ("native", "split")):
            field = f"actor/direct/cost_{name}_seconds"
            values = [float(row["metrics"][field]) for row in rows]
            need(all(0 < v < math.inf for v in values), f"Invalid paired {name} measurements")
            paired[name + "_seconds"] = values
    return dict(status="PASS", identity=c.identity, case=c.cost_case, method=c.cost_method,
                start=START, step=c.segment_limit, nodes=nodes, measured_steps=steps,
                scope="paired_components_including_both_paths" if probe else "ten_update_cycle",
                seconds=seconds, node_hours=hours, response_tokens=tokens,
                node_hours_per_million_tokens=hours*1e6/tokens, endpoint=endpoint,
                windows=windows, attempts=attempts, segmented=len(attempts) > 1,
                excluded_save_seconds=excluded/1e9, **paired)


class Trainer(MOPDTrainer):
    def init_workers(self):
        from . import cost_topology
        super().init_workers()
        c = self.config.mopd
        self.folder = Path(c.run_dir) / "attempts" / os.environ["D4_MOPD_ATTEMPT"]
        self.mode = cost_topology.mode(self.config)
        need(self.mode == c.cost_method and self.train_dataloader.sampler is self.plan.sampler
             and len(self.train_dataloader) == self.total_training_steps == 200
             and self.train_dataloader.num_workers == 0 and not self.use_critic,
             "Unexpected benchmark loader, actor or horizon")
        cost_topology.init_replica(self)
        self._install_clocks()

    def _install_clocks(self):
        c = self.config.mopd
        self.windows = []
        self.synced = c.segment_start - 1
        self.recovered = self.staged = self.yielded = None
        self.save_ns = 0
        sync = self.checkpoint_manager.update_weights
        generate = self.async_rollout_manager.generate_sequences

        def record_sync(global_steps=None):
            need(global_steps == self.global_steps == self.synced + 1 == self.plan.completed
                 and global_steps <= self.plan.end, "Stale benchmark sync")
            # The regular verl checkpoint point precedes publication while the
            # rollout replicas are still asleep. Publish the proof only after
            # this sync and the next verified draw, never from a partial save.
            if (c.get("cost_queue") == "reserved" and c.segment_start < global_steps < self.plan.end - 1
                    and (global_steps == (172 if c.cost_case in PROBES else 175)
                         or recovery.handoff(self.folder))):
                save_start = time.monotonic_ns()
                self.staged = recovery.stage(self, global_steps)
                self.save_ns += time.monotonic_ns() - save_start
            before = time.monotonic()
            metrics = sync(global_steps)
            elapsed = time.monotonic() - before
            replicas = len(self.checkpoint_manager.replicas)
            need(replicas == (2 if c.cost_case == "single" else 4), "Wrong replica count")
            evidence = {}
            if c.cost_case == "single":
                from .trainer import _single_versions
                evidence["versions"] = _single_versions(self.checkpoint_manager, global_steps)
            self.synced = global_steps
            write(self.folder / f"sync_{global_steps}.json",
                  dict(status="PASS", identity=c.identity, step=global_steps, at_utc=now(),
                       seconds=elapsed, metrics=plain(metrics), replicas=replicas, **evidence))
            return metrics

        def timed_generate(prompts):
            step, info = self.global_steps, prompts.non_tensor_batch
            need(not prompts.meta_info.get("validate") and step == prompts.meta_info["global_steps"]
                 and step == self.synced + 1 and not (Path(c.run_dir) / "STOP").exists(),
                 "Unexpected benchmark generation")
            draw = self.plan.bind(step, [r["sample_id"] for r in info["extra_info"]],
                                  list(info["data_source"]))
            # This point is reached exactly once for every real training batch,
            # including the final unused lookahead. Contiguous windows count
            # wall time of concurrent work only once, including the next draw.
            boundary = time.monotonic_ns()
            if step == c.segment_start + 1 and self.recovered:
                need(self.recovered["next_draw"] == draw, "Recovery lookahead mismatch")
            if step > c.segment_start + 1:
                duration = boundary - self.window_start - self.save_ns
                need(duration > 0, "Invalid net cost timing")
                window = dict(step=step-1, start_ns=self.window_start, end_ns=boundary,
                              seconds=duration/1e9, next_draw=draw, draw=self.current_draw,
                              excluded_save_ns=self.save_ns, attempt=self.folder.name,
                              resumed_from=c.segment_start, queue=c.get("cost_queue", "spot"))
                self.windows.append(window)
                write(self.folder / f"cost_step_{step-1}.json", window)
            self.save_ns = 0
            if self.staged is not None:
                publication_start = time.monotonic_ns()
                recovery.publish(self.folder, step-1, draw)
                self.staged = None
                if recovery.handoff(self.folder):
                    self.yielded = dict(step=step-1, identity=c.identity, attempt=self.folder.name)
                    raise Boundary()
                self.save_ns = time.monotonic_ns() - publication_start
            if step == self.plan.end + 1:
                self.endpoint = draw
                raise Boundary()
            self.window_start = boundary
            self.current_draw = draw
            return generate(prompts)

        self.checkpoint_manager.update_weights = record_sync
        self.async_rollout_manager.generate_sequences = timed_generate

    def _load_checkpoint(self):
        phase_runtime.assert_training_ready(self)
        c = self.config.mopd
        guard(self.config, self.folder)
        src = Path(c.cost_checkpoint).resolve(strict=True)
        proof = read(src / "mopd_complete.json")
        need(proof["identity"] == read(c.manifest_path)["identity"] and proof["status"] == "PASS"
             and proof["arm"] == "domain_mix" and proof["step"] == START
             and proof["sampler_identity"] == self.plan.mix.identity, "Expected the verified Mix170 snapshot")
        checkpoints.validate_native(src, START)
        need(checkpoints.inventory(src) == proof["contents"], "Benchmark source inventory changed")
        self.mopd_started = time.monotonic()
        start = c.segment_start
        if start > START:
            self.recovered, self.windows = recovery.prefix(self.folder, self.plan, start, c.cost_resume_folder)
            src = Path(self.recovered["path"])
            proof = read(src / "mopd_complete.json")
            need(proof["sampler_identity"] == self.plan.sampler.identity, "Recovery sampler changed")
        self.global_steps = self.mopd_loaded_step = start
        # Same actor loader as RayPPOTrainer._load_checkpoint. Deliberately avoid
        # loading vanilla data.pt into a different sampler. The common Mix plan
        # is checked against the native marker, then positioned at exactly 170.
        with self.phase_runtime.recorder.stage("checkpoint_load", step=start):
            self.actor_rollout_wg.load_checkpoint(str(src / "actor"), del_local_after_load=False)
            driver = torch.load(src / "driver.pt", weights_only=False, map_location="cpu")
            random.setstate(driver["random"])
            np.random.set_state(driver["numpy"])
            torch.set_rng_state(driver["torch"])
        write(self.folder / "resume.json", dict(
            identity=c.identity, step=start, checkpoint=str(src), source_marker=digest(proof),
            restore_seconds=time.monotonic()-self.mopd_started, resumed_from=c.get("cost_resume_folder", ""),
            model_optimizer_scheduler_rng=True, vllm_sampling_rng_bitwise_restored=False,
            sampler_reconstructed=True, sampler_identity=self.plan.sampler.identity,
            sampler_step=self.plan.sampler.cursor//BATCH, d3_history_steps=self.plan.base,
            d3_history_state=self.plan.history_state, cost_only=True))

    def _save_checkpoint(self):
        raise RuntimeError("Cost benchmarks may never save a checkpoint")

    def _validate(self):
        raise RuntimeError("Cost benchmarks may never enter validation")

    def _prune_checkpoints(self):
        raise RuntimeError("Cost benchmarks may never prune checkpoints")

    def _update_actor(self, batch):
        from . import cost_engine, cost_topology
        phase_runtime.assert_training_ready(self)
        c, step = self.config.mopd, self.global_steps
        need(step == self.synced + 1 <= self.plan.end and self.plan.pending is not None
             and not (Path(c.run_dir) / "STOP").exists(), "Unexpected benchmark update")
        row = check_batch(batch, c.effective_spec, "d3_r1", step, self.plan.pending,
                          expected_counts=self.plan.draw["counts"])
        start = time.monotonic()
        kl = domain_kl(batch) if self.plan.d3 is not None else None
        kl_seconds = time.monotonic()-start if kl is not None else 0.
        start = time.monotonic()
        verifier = cost_topology.score(self, batch)
        rewards = None
        if self.mode == "single_probe":
            rewards = batch.batch["influence_reward"]
            need(tuple(rewards.shape) == (BATCH,) and torch.isfinite(rewards).all().item()
                 and ((rewards >= 0) & (rewards <= 1)).all().item(), "Invalid training verifier reward")
            rewards = rewards.tolist()
        else:
            need(verifier is None and "influence_reward" not in batch.batch, "Unexpected verifier cost")
        verifier_seconds = time.monotonic()-start if rewards is not None else 0.
        need((batch.batch["token_level_rewards"] == 0).all().item(), "Verifier leaked into MOPD")
        start = time.monotonic()
        with self.phase_runtime.recorder.stage("student_update", step=step):
            raw = cost_engine.update(self, batch, self.mode, rewards=rewards)
        actor_seconds = time.monotonic()-start
        metrics = plain(raw)
        need("actor/grad_norm" in metrics and all(
            np.isfinite(np.asarray(v)).all() for k, v in metrics.items()
            if "grad_norm" in k or "distillation/loss" in k or k.startswith("actor/direct/")),
            "Missing or nonfinite actor metrics")
        curriculum = self.plan.commit(step, kl)
        row.update(identity=c.identity, step=step, case=c.cost_case, method=self.mode, at_utc=now(),
                   metrics=metrics, curriculum=plain(curriculum), kl_seconds=kl_seconds,
                   verifier=plain(verifier), verifier_seconds=verifier_seconds,
                   actor_update_seconds=actor_seconds, optimizer_updates_per_rollout_batch=1,
                   elapsed_attempt_seconds=time.monotonic()-self.mopd_started)
        write(self.folder / f"update_{step}.json", row)
        return DataProto(meta_info={"metrics": raw})


@ray.remote
class Runner(BaseTaskRunner):
    def run(self, config):
        from . import cost_topology
        c = config.mopd
        folder = Path(c.run_dir) / "attempts" / os.environ["D4_MOPD_ATTEMPT"]
        guard(config, folder)
        os.environ["VERL_FILE_LOGGER_PATH"] = str(folder / "metrics.jsonl")
        seed = c.effective_spec.seed
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        with cost_topology.install(config):
            _, group = self.add_actor_rollout_worker(config)
            cost_topology.install_worker(self, config)
            self.add_teacher_model_resource_pool(config)
            self.add_reward_model_resource_pool(config)
            validate_config(config, use_reference_policy=False, use_critic=False)
            model = omega_conf_to_dataclass(config.actor_rollout_ref.model)
            train, val = [create_rl_dataset(files, config.data, model.tokenizer, model.processor, is_train=flag)
                          for files, flag in [(config.data.train_files, True), (config.data.val_files, False)]]
            plan = CostSampler(train.rows, OmegaConf.to_container(c.effective_spec, resolve=True),
                               c.upstream, c.cost_history, c.cost_case)
            trainer = Trainer(config=config, tokenizer=model.tokenizer, processor=model.processor,
                              role_worker_mapping=self.role_worker_mapping,
                              resource_pool_manager=phase_runtime.shared_resource_pool_manager(config, self.mapping),
                              ray_worker_group_cls=group, train_dataset=train, val_dataset=val,
                              collate_fn=collate_fn, train_sampler=plan.sampler)
            trainer.plan = plan
            trainer.init_workers()
            try:
                trainer.fit()
            except Boundary:
                end = trainer.yielded["step"] if trainer.yielded else c.segment_limit
                need(trainer.global_steps == end + 1 and trainer.synced == end
                     and trainer.plan.completed == end, "Unexpected cost boundary")
            else:
                raise RuntimeError("Cost benchmark missed the lookahead boundary")
            finally:
                trainer._shutdown_dump_executor()
            if trainer.yielded:
                write(folder / "yield.json", trainer.yielded)
                return
            report = summary(folder, c, trainer.windows, trainer.endpoint)
            write(folder / "cost_summary.json", report)
            write(folder / "driver_done.json", dict(identity=c.identity, start=START, step=c.segment_limit,
                  summary_sha256=digest(report), sampler=trainer.plan.sampler.identity))
