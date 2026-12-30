"""Eight-rank actor with training-only reward scoring and signed Direct influence."""
from contextlib import nullcontext
from datetime import datetime, timezone
import os
from pathlib import Path
import random
import time

import numpy as np
import ray
import torch
from omegaconf import OmegaConf
from verl.trainer.main_ppo_v0 import BaseTaskRunner
from verl.trainer.ppo.ray_trainer import RayPPOTrainer
from verl.trainer.ppo.utils import create_rl_dataset
from verl.utils.config import omega_conf_to_dataclass, validate_config
from verl.utils.dataset.rl_dataset import collate_fn

from d4_teachers.common import need, now, read, write
from d4_mopd.integration import MOPDTrainer, check_batch, plain
from d4_mopd import phase_runtime
from d3_verl import topology
from d4_mopd import DOMAINS
from . import engine, reward
from .control import require_save_headroom
from .receipts import handoff_ready, verify_recovery_validation
from .sampler import DirectSampler, domain_kl
from .scale_rollout import P01_CASES, dual_training_start


class MeasurementDone(Exception):
    """Stop after the H35 projections, before committing the sampler or changing weights."""


class Boundary(Exception):
    """All active student replicas have installed the final segment version."""


class Handoff(Exception):
    """The single-node writer finished an update, native save and weight sync."""


def _dual_training(c):
    """Keep the two-node production actor separate from the one-update recovery test."""
    if c.get("p01"):
        need(c.p01 in P01_CASES and c.p01 == os.environ["DIRECT_P01_CASE"]
             and os.environ["DIRECT_P01_DIR"] == c.run_dir and c.direct_arm == c.p01[0]
             and int(c.p01[1:]) == c.segment_start == c.segment_limit-1
             and c.scale_nodes == 2 and c.optimized_dual and c.dual_training,
             "Unbound diagnostic trainer")
        return True
    enabled = c.get("dual_training", False)
    optimized = c.get("optimized_dual", False)
    need(type(optimized) is bool and (not optimized or enabled is True),
         "Optimized Direct requires two-node training")
    need(type(enabled) is bool and (not enabled or (
        c.get("scale_nodes") == 2 and c.direct_arm in ("a", "b") and c.arm == "direct_" + c.direct_arm
        and c.get("fast_validation") is True and not c.get("three_spot") and not c.get("dual_recovery")
        and c.execution_profile == topology.PROFILE and type(c.direct_tau) in (int, float)
        and (0 < c.direct_tau < float("inf") if c.direct_arm == "a" else c.direct_tau == 0)
        and dual_training_start(c.segment_start, c.direct_arm) and c.segment_start > 0 and c.segment_limit == 200)),
        "Invalid Direct two-node training segment")
    return enabled


def _live_successor(folder):
    """A queued, stale or withdrawn successor cannot stop the current writer."""
    try:
        proof = read(folder / "successor.json")
        target = Path(proof["folder"])
        if target == folder or target.parent != folder.parent or target.resolve(strict=True) != target:
            return False
        beat = read(target / "standby.json")
        current = datetime.now(timezone.utc)
        return (all(isinstance(proof[k], str) and proof[k] and proof[k] == beat[k] for k in ("id", "slot_sha"))
                and 0 <= (current - datetime.fromisoformat(proof["utc"])).total_seconds() <= 180
                and 0 <= (current - datetime.fromisoformat(beat["utc"])).total_seconds() <= 100
                and not (target / "revoked.json").exists() and not (target / "standby_exit.json").exists())
    except (OSError, ValueError, TypeError, KeyError, RuntimeError):
        return False


def _single_versions(manager, step):
    replicas = manager.replicas
    need(manager.backend == "naive" and not manager.student_asleep
         and [r.replica_rank for r in replicas] == [0, 1]
         and all(r.world_size == 4 and r.rollout_mode.name == "HYBRID" for r in replicas),
         "Expected two awake hybrid TP4 replicas")
    versions = ray.get([r.server_handle.__ray_call__.remote(topology._version) for r in replicas],
                       timeout=120)
    need(versions == [(0, step), (1, step)], "Stale single-node weight version")
    return versions


class Trainer(MOPDTrainer):
    def init_workers(self):
        super().init_workers()
        c = self.config.mopd
        self.folder = Path(c.run_dir) / "attempts" / os.environ["D4_MOPD_ATTEMPT"]
        shared = c.get("dual_recovery") or c.get("optimized_dual")
        if shared:
            from . import dual_forward
            dual_forward.install(self)
        if c.get("scale_nodes") in (3, 4) or shared:
            from . import scale_reward
            scale_reward.init_replica(self)
        self.sampler = self.train_dataloader.sampler
        need(self.sampler.identity == c.sampler_identity and len(self.train_dataloader) == 200
             and self.total_training_steps == 200 and self.train_dataloader.num_workers == 0,
             "Unexpected Direct DataLoader or horizon")
        sync = self.checkpoint_manager.update_weights

        def record_sync(global_steps=None):
            if c.get("p01") == "a0":
                need(global_steps == 0 and not (self.folder / "sync_0.json").exists(),
                     "Initial-weight diagnostic must publish exactly once, at step zero")
            before = time.monotonic()
            metrics = sync(global_steps)
            need(global_steps == self.global_steps, "Sync step mismatch")
            evidence = {}
            if _dual_training(c):
                need(len(self.checkpoint_manager.replicas) == 4, "Expected four live rollout replicas")
            if c.execution_profile == phase_runtime.PROFILE:
                evidence["versions"] = _single_versions(self.checkpoint_manager, global_steps)
            write(self.folder / f"sync_{global_steps}.json",
                  dict(status="PASS", identity=c.identity, step=global_steps, at_utc=now(),
                       seconds=time.monotonic()-before, metrics=plain(metrics),
                       replicas=len(self.checkpoint_manager.replicas), **evidence))
            if global_steps == c.segment_limit and (global_steps in (2, 4, 8) or c.get("dual_recovery") or c.get("p01")):
                raise Boundary()
            if (c.execution_profile == phase_runtime.PROFILE and c.segment_limit == 200
                    and c.segment_start < global_steps < 200 and global_steps % 5 == 0
                    and (self.folder / "handoff.json").is_file()):
                req = read(self.folder / "request.json")
                need(req["identity"] == c.identity and req["folder"] == str(self.folder)
                     and req["start"] == c.segment_start and req["arm"] == c.direct_arm,
                     "Changed handoff request")
                if handoff_ready(req, global_steps) and _live_successor(self.folder):
                    raise Handoff()
            return metrics
        self.checkpoint_manager.update_weights = record_sync

    def _load_checkpoint(self):
        c = self.config.mopd
        if c.get("p01") == "a0":
            target = Path(self.config.trainer.default_local_dir)
            need(_dual_training(c) and engine.h35_active(1) and c.test_checkpoint is None
                 and target == Path(c.run_dir) / "checkpoints" and not target.is_symlink()
                 and not any(target.glob("global_step_*")), "Expected released weights with no checkpoint")
        super()._load_checkpoint()
        need(self.global_steps == c.segment_start, "Controller and native checkpoint disagree")
        if c.get("p01") == "a0":
            need(self.global_steps == self.mopd_loaded_step == self.sampler.cursor == 0
                 and not self.sampler.pending_ids and self.sampler.ratios == dict.fromkeys(DOMAINS, .25)
                 and self.config.trainer.resume_mode == "disable" and not self.config.trainer.val_before_train,
                 "Initial-weight diagnostic must start with a fresh uniform Direct A draw")
        if self.global_steps:
            path = Path(self.config.trainer.default_local_dir) / f"global_step_{self.global_steps}"
            proof = read(path / "direct.json")
            # StatefulDataLoader can restore lazily on first iteration. Reconstruct
            # the exact committed state immediately, even for a validation-only retry.
            self.sampler.load_state_dict(proof["sampler"])
            need(self.sampler.cursor == self.global_steps * 2048, "Direct cursor not aligned")
            if _dual_training(c):
                need(self.sampler.tau == c.direct_tau and self.sampler.state_dict() == proof["sampler"],
                     "Dual training did not restore the Direct curriculum")
            if c.get("dual_recovery"):
                # The parent disables validation off the regular ten-step cadence.
                # Only this private diagnostic evaluates its restored A55 weights.
                need(self.global_steps == 55 and c.segment_limit == 56 and c.direct_arm == "a"
                     and self.sampler.tau == c.direct_tau > 0, "Unexpected A55 curriculum or boundary")
                self.config.trainer.val_before_train = True
            if self.global_steps % 10 == 0 and not c.get("p01"):
                need(self.config.trainer.val_before_train and self.config.trainer.test_freq == 10,
                     "Required validation disabled at checkpoint restart")
        self.expected_cursor = self.sampler.cursor
        write(self.folder / "curriculum_resume.json",
              dict(step=self.global_steps, identity=c.identity, ratios=self.sampler.ratios, sampler=self.sampler.state_dict()["sha256"]))

    def _save_checkpoint(self):
        need(not self.config.mopd.get("p01") and self.config.mopd.direct_arm != "probe" and not self.config.mopd.get("dual_recovery"),
             "Diagnostics may never save a training checkpoint")
        require_save_headroom(self.folder)
        return super()._save_checkpoint()

    def _validate(self):
        c = self.config.mopd
        need(not c.get("p01"), "Unexpected diagnostic validation")
        if not c.get("dual_recovery"):
            return super()._validate()
        # The regular MOPD validation path writes canonical scores and prunes
        # checkpoints. Keep this one validation in the diagnostic attempt only.
        need(self.global_steps == self.mopd_loaded_step == c.segment_start == 55 and c.arm == "direct_a"
             and len(self.val_dataloader) == 1 and len(self.val_dataset) == 1024
             and Path(self.config.trainer.validation_data_dir) == self.folder / "validation_generations"
             and not (self.folder / "validation_generations/55.jsonl").exists()
             and not (self.folder / "validation_55.json").exists(), "Unexpected dual recovery validation")
        before = self.sampler.state_dict()["sha256"]
        started = time.monotonic()
        metrics = plain(RayPPOTrainer._validate(self))
        for future in self._dump_futures:
            future.result()
        need(before == self.sampler.state_dict()["sha256"], "Validation changed the recovered curriculum")
        row = dict(status="PASS", step=55, identity=c.identity, arm=c.arm, split="validation",
                   dual_recovery=True, sampler=before, metrics=metrics, at_utc=now(),
                   seconds=time.monotonic()-started)
        verify_recovery_validation(self.folder, row, c.manifest_path, c.identity, before)
        write(self.folder / "validation_55.json", row)
        return metrics

    def _save_sampler_evidence(self, folder):
        state = self.sampler.state_dict()
        need(state["cursor"] == self.global_steps * 2048, "Uncommitted Direct state")
        write(folder / "direct.json", dict(step=self.global_steps, sampler=state,
              identity=self.config.mopd.identity, source_attempt=self.folder.name,
              loaded_step=self.mopd_loaded_step))

    def _update_actor(self, batch):
        phase_runtime.assert_training_ready(self)
        c, step = self.config.mopd, self.global_steps
        need(not (Path(c.run_dir) / "STOP").exists(), "STOP requested")
        if c.get("p01") == "a0":
            need(step == 1 and engine.h35_active(step) and self.sampler.counts == dict.fromkeys(DOMAINS, 512),
                 "Unexpected initial-weight measurement")
        need(step <= c.segment_limit and self.sampler.cursor == step * 2048 == self.expected_cursor + 2048,
             "Stale or prefetched curriculum draw")
        record = check_batch(batch, c.effective_spec, c.arm, step, self.sampler.pending_ids,
                             expected_counts=self.sampler.counts)
        kl = domain_kl(batch)
        scale = c.get("scale_nodes") in (3, 4)
        dual = c.get("dual_recovery") is True
        if dual:
            need(step == 56 and (self.folder / "validation_55.json").is_file()
                 and not (self.folder / "update_56.json").exists(), "Expected one update after validation")
        # First use the production parallel path with a serial control. The
        # second draw estimates tau and verifies Adam on identical packings.
        aligned = bool(c.get("three_spot") and c.direct_arm == "probe" and step == 2)
        is_probe = c.direct_arm == "probe" and (not scale or aligned)
        if scale or dual or _dual_training(c):
            from . import scale_scoring, scale_reward
            verifier = scale_scoring.attach_rewards(batch, self.tokenizer, c.manifest_path, self.folder, step)
        else:
            with self.phase_runtime.recorder.stage("training_verifier", step=step):
                verifier = reward.attach_rewards(batch, self.tokenizer, c.manifest_path, self.folder, step)
        weights = batch.batch["influence_reward"]
        need(tuple(weights.shape) == (2048,) and torch.isfinite(weights).all().item()
             and ((weights >= 0) & (weights <= 1)).all().item(), "Invalid verifier results")
        engine.prepare_batch(batch, weights.tolist(), step=step, probe=is_probe, aligned_probe=aligned)
        need((batch.batch["token_level_rewards"] == 0).all().item(), "Leaked verifier into MOPD loss")
        started = time.monotonic()
        with self.phase_runtime.recorder.stage("student_update", step=step):
            result = (scale_reward.update(self, batch) if (scale or dual or c.get("optimized_dual")) and not aligned
                      else RayPPOTrainer._update_actor(self, batch))
        metrics = plain(result.meta_info["metrics"])
        checked = {k: v for k, v in metrics.items() if "grad_norm" in k or "distillation/loss" in k}
        need(any("grad_norm" in key for key in checked) and
             all(np.isfinite(np.asarray(v)).all() for v in checked.values()), "Missing/nonfinite update metrics")
        diagnostic = plain(engine.read_result(result))
        if is_probe and step == 1:
            need(diagnostic["status"] == "PRIMED" and diagnostic["influence"] is None,
                 "Expected one native update to initialize optimizer")
            # First probe draw has no influence observation or adaptive sampling.
            obs = dict.fromkeys(DOMAINS, 0.0)
        else:
            need(diagnostic["status"] == "PASS", "Unverified gradient computation")
            obs = diagnostic["influence"]
            if is_probe:
                need(np.isfinite(diagnostic["probe_tau"]) and diagnostic["probe_tau"] > 0,
                     "Missing weak signal calibration")
        if c.get("p01") and engine.h35_active(step):
            from d3_mopd.curriculum import digest
            need((c.p01, step) in (("a0", 1), ("a10", 11)) and diagnostic["metrics"]["h35_no_update"] == 1,
                 "Unbound H35 measurement")
            draw = dict(counts=self.sampler.counts, ratios=self.sampler.ratios,
                        ordered_ids=digest(self.sampler.pending_ids))
            write(self.folder / "h35_measurement.json",
                  dict(step=step, identity=c.identity, at_utc=now(), draw=draw, direct=diagnostic,
                       verifier=plain(verifier), optimizer_steps=0, elapsed=time.monotonic()-started))
            raise MeasurementDone()
        curriculum = self.sampler.commit(step, obs)
        curriculum["kl"] = kl
        self.expected_cursor = self.sampler.cursor
        record.update(step=step, identity=c.identity, at_utc=now(), curriculum=curriculum,
                      actor_update_seconds=time.monotonic()-started, metrics=metrics,
                      direct=diagnostic, verifier=plain(verifier),
                      optimizer_updates_per_rollout_batch=1,
                      elapsed_attempt_seconds=time.monotonic()-self.mopd_started)
        write(self.folder / f"update_{step}.json", record)
        return result


@ray.remote
class Runner(BaseTaskRunner):
    def run(self, config):
        c = config.mopd
        folder = Path(c.run_dir) / "attempts" / os.environ["D4_MOPD_ATTEMPT"]
        os.environ["VERL_FILE_LOGGER_PATH"] = str(folder / "metrics.jsonl")
        seed = c.effective_spec.seed
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        single = c.execution_profile == phase_runtime.PROFILE
        dual = c.get("dual_recovery") is True
        need((single or c.execution_profile == topology.PROFILE)
             and (c.direct_arm in ("a", "b")
                  or (c.direct_arm == "probe" and c.segment_start == 0 and c.segment_limit == 2)),
             "Unregistered Direct execution layout")
        if _dual_training(c) or dual:
            from . import scale_topology
            need(not single and scale_topology.validate_config(config) == 2, "Invalid two-node Direct job")
            # The optimized worker shares node two with the parked teachers.
            from . import scale_reward
            context, workers = scale_topology.install(), scale_reward if dual or c.get("optimized_dual") else engine
        elif c.get("scale_nodes") is not None:
            from . import scale_reward, scale_topology
            need(not single and (c.scale_nodes == 3 if c.get("three_spot")
                 else c.scale_nodes in (3, 4) and c.direct_arm == "probe"), "Invalid scale job")
            context, workers = scale_topology.install(), scale_reward
        else:
            context, workers = (nullcontext() if single else topology.install()), engine
        with context:
            _, group = self.add_actor_rollout_worker(config)
            workers.install_worker(self)
            self.add_teacher_model_resource_pool(config)
            self.add_reward_model_resource_pool(config)
            validate_config(config, use_reference_policy=False, use_critic=False)
            model = omega_conf_to_dataclass(config.actor_rollout_ref.model)
            train, val = [create_rl_dataset(files, config.data, model.tokenizer, model.processor, is_train=flag)
                          for files, flag in [(config.data.train_files, True), (config.data.val_files, False)]]
            sampler = DirectSampler(train.rows, OmegaConf.to_container(c.effective_spec, resolve=True), c.upstream,
                                    arm=c.direct_arm, tau=c.direct_tau)
            trainer = Trainer(config=config, tokenizer=model.tokenizer, processor=model.processor,
                              role_worker_mapping=self.role_worker_mapping,
                              resource_pool_manager=phase_runtime.shared_resource_pool_manager(config, self.mapping),
                              ray_worker_group_cls=group, train_dataset=train, val_dataset=val,
                              collate_fn=collate_fn, train_sampler=sampler)
            trainer.init_workers()
            if c.get("validation_only"):
                from .val_replay import evaluate
                evaluate(trainer, folder)
                return
            end, evidence = c.segment_limit, {}
            try:
                trainer.fit()
            except MeasurementDone:
                start = c.segment_start
                need((c.get("p01"), start) in (("a0", 0), ("a10", 10)) and engine.h35_active(end)
                     and end == trainer.global_steps == start + 1 and trainer.mopd_loaded_step == start
                     and (folder / f"sync_{start}.json").is_file() and not (folder / f"sync_{end}.json").exists()
                     and sampler.cursor == end * 2048 and (folder / "h35_measurement.json").is_file(),
                     "Invalid H35 boundary")
                write(folder / "driver_done.json",
                      dict(identity=c.identity, start=start, step=end, weight_step=start, p01=c.p01,
                           terminal_draw=sampler.cursor, optimizer_steps=0))
                return
            except Boundary:
                need(c.segment_limit == trainer.global_steps and (c.segment_limit in (2, 4, 8) or dual or c.get("p01")),
                     "Unexpected qualification interrupt")
                if c.get("p01"):
                    evidence["p01"] = c.p01
                    evidence["terminal_draw"] = sampler.cursor
                if dual:
                    evidence["dual_recovery"] = True
                    evidence["sampler_after"] = sampler.state_dict()
            except Handoff:
                end = trainer.global_steps
                need(single and c.segment_limit == 200 and c.segment_start < end < 200 and end % 5 == 0,
                     "Unexpected checkpoint handoff")
                evidence["handoff_to_nodes"] = 2
            finally:
                if dual or c.get("p01"):
                    trainer._shutdown_dump_executor()
            need(not dual or evidence.get("dual_recovery"), "Dual recovery missed its final sync boundary")
            need((folder / f"sync_{end}.json").exists(), "Missing final weight sync")
            write(folder / "driver_done.json", dict(identity=c.identity, start=trainer.mopd_loaded_step,
                  step=end, sampler=sampler.state_dict()["sha256"], **evidence))
