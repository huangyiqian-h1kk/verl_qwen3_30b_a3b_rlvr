"""D³ uses the existing verl MOPD optimizer, with a synchronous adaptive sampler."""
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
from . import topology
from .control import require_save_headroom
from .sampler import D3Sampler, domain_kl


class Boundary(Exception):
    """Full state committed and both rollout pools have installed the new version."""


class Trainer(MOPDTrainer):
    def init_workers(self):
        super().init_workers()
        c = self.config.mopd
        self.folder = Path(c.run_dir) / "attempts" / os.environ["D4_MOPD_ATTEMPT"]
        self.sampler = self.train_dataloader.sampler
        need(self.sampler.identity == c.sampler_identity and len(self.train_dataloader) == 200
             and self.total_training_steps == 200 and self.train_dataloader.num_workers == 0,
             "Unexpected D3 DataLoader or horizon")
        sync = self.checkpoint_manager.update_weights

        def record_sync(global_steps=None):
            before = time.monotonic()
            metrics = sync(global_steps)
            need(global_steps == self.global_steps, "Sync step mismatch")
            write(self.folder / f"sync_{global_steps}.json",
                  dict(status="PASS", identity=c.identity, step=global_steps, at_utc=now(),
                       seconds=time.monotonic()-before, metrics=plain(metrics), replicas=4))
            if global_steps == c.segment_limit and global_steps in (4, 8):
                raise Boundary()
            return metrics
        self.checkpoint_manager.update_weights = record_sync

    def _load_checkpoint(self):
        super()._load_checkpoint()
        c = self.config.mopd
        need(self.global_steps == c.segment_start, "Controller and native checkpoint disagree")
        if self.global_steps:
            path = Path(self.config.trainer.default_local_dir) / f"global_step_{self.global_steps}"
            proof = read(path / "d3.json")
            # StatefulDataLoader can restore lazily on first iteration. Reconstruct
            # the exact committed state immediately, even for a validation-only retry.
            self.sampler.load_state_dict(proof["sampler"])
            need(self.sampler.cursor == self.global_steps * 2048, "D3 cursor not aligned")
        self.expected_cursor = self.sampler.cursor
        write(self.folder / "curriculum_resume.json",
              dict(step=self.global_steps, identity=c.identity, sampler=self.sampler.state_dict()["sha256"]))

    def _save_checkpoint(self):
        require_save_headroom(self.folder)
        return super()._save_checkpoint()

    def _save_sampler_evidence(self, folder):
        state = self.sampler.state_dict()
        need(state["cursor"] == self.global_steps * 2048, "Uncommitted D3 state")
        write(folder / "d3.json", dict(step=self.global_steps, sampler=state,
              identity=self.config.mopd.identity, source_attempt=self.folder.name,
              loaded_step=self.mopd_loaded_step))

    def _update_actor(self, batch):
        phase_runtime.assert_training_ready(self)
        c, step = self.config.mopd, self.global_steps
        need(not (Path(c.run_dir) / "STOP").exists(), "STOP requested")
        need(step <= c.segment_limit and self.sampler.cursor == step * 2048 == self.expected_cursor + 2048,
             "Stale or prefetched curriculum draw")
        record = check_batch(batch, c.effective_spec, c.arm, step, self.sampler.pending_ids,
                             expected_counts=self.sampler.counts)
        kl = domain_kl(batch)
        started = time.monotonic()
        with self.phase_runtime.recorder.stage("student_update", step=step):
            result = RayPPOTrainer._update_actor(self, batch)
        metrics = plain(result.meta_info["metrics"])
        checked = {k: v for k, v in metrics.items() if "grad_norm" in k or "distillation/loss" in k}
        need(any("grad_norm" in key for key in checked) and
             all(np.isfinite(np.asarray(v)).all() for v in checked.values()), "Missing/nonfinite update metrics")
        curriculum = self.sampler.commit(step, kl)
        self.expected_cursor = self.sampler.cursor
        record.update(step=step, identity=c.identity, at_utc=now(), curriculum=curriculum,
                      actor_update_seconds=time.monotonic()-started, metrics=metrics,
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
        with topology.install():
            _, group = self.add_actor_rollout_worker(config)
            self.add_teacher_model_resource_pool(config)
            self.add_reward_model_resource_pool(config)
            validate_config(config, use_reference_policy=False, use_critic=False)
            model = omega_conf_to_dataclass(config.actor_rollout_ref.model)
            train, val = [create_rl_dataset(files, config.data, model.tokenizer, model.processor, is_train=flag)
                          for files, flag in [(config.data.train_files, True), (config.data.val_files, False)]]
            sampler = D3Sampler(train.rows, OmegaConf.to_container(c.effective_spec, resolve=True), c.upstream)
            trainer = Trainer(config=config, tokenizer=model.tokenizer, processor=model.processor,
                              role_worker_mapping=self.role_worker_mapping,
                              resource_pool_manager=phase_runtime.shared_resource_pool_manager(config, self.mapping),
                              ray_worker_group_cls=group, train_dataset=train, val_dataset=val,
                              collate_fn=collate_fn, train_sampler=sampler)
            trainer.init_workers()
            try:
                trainer.fit()
            except Boundary:
                need(c.segment_limit == trainer.global_steps and c.segment_limit in (4, 8),
                     "Unexpected qualification interrupt")
            need((folder / f"sync_{c.segment_limit}.json").exists(), "Missing final weight sync")
            write(folder / "driver_done.json", dict(identity=c.identity, start=trainer.mopd_loaded_step,
                  step=c.segment_limit, sampler=sampler.state_dict()["sha256"]))
