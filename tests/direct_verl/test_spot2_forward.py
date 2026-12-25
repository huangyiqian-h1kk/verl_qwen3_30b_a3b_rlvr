"""Optimized production uses fresh student forwards and returns the shared pool every step."""
import asyncio
from copy import deepcopy
import json
from time import monotonic_ns

import pytest
import torch

from d4_mopd import DOMAINS
from d4_mopd.phase_runtime import FIELDS
from d4_teachers.common import digest, read, write
from direct_verl import dual_forward as df, scale_topology as top
from test_dual_forward import probe  # noqa: F401
from test_dual_train_topology import draw, router, Error


def production(trainer, arm, start):
    trainer.config.mopd.update(dict(optimized_dual=True, dual_recovery=False, dual_training=True,
        fast_validation=True, direct_arm=arm, arm="direct_" + arm, segment_start=start, segment_limit=200))
    trainer.checkpoint_manager.published_step = start
    trainer.global_steps = start + 1


@pytest.mark.parametrize("arm,start", [("a", 95), ("b", 85)])
def test_fresh_forward_after_resume(probe, arm, start):
    trainer, template, _, _, started = probe
    production(trainer, arm, start)
    df.install(trainer)
    runtime = trainer.phase_runtime

    async def score(batch):
        begin = monotonic_ns()
        assert await asyncio.to_thread(started.wait, 20)
        records = [dict(uid=uid) for uid in batch.non_tensor_batch[FIELDS[0]]]
        end = monotonic_ns()
        step = trainer.global_steps
        write(trainer.folder / f"influence_verifier/step_{step}/scores.json", dict(records=records))
        write(trainer.folder / f"scoring_step_{step}.json",
              dict(step=step, status="PASS", rows=2048, records_sha256=digest(records),
                   calls=[dict(start_ns=begin, end_ns=end)], cpu_start_ns=begin, cpu_end_ns=end))
        return batch

    for step in (start+1, start+2):
        started.clear()
        trainer.global_steps = step
        runtime.checkpoint.published_step = step-1
        runtime.checkpoint.student_asleep = False

        async def generation():
            batch = deepcopy(template)
            batch.batch["input_ids"] += step
            return batch

        batch = asyncio.run(runtime.generate(generation, score, validate=False, expected_count=2048))
        assert runtime.teachers.phase_state == "ASLEEP" and runtime.checkpoint.student_asleep
        batch.non_tensor_batch["uid"] = batch.non_tensor_batch[FIELDS[0]].copy()
        trainer._balance_batch(batch, metrics={})
        batch.meta_info.update(temperature=.75, global_token_num=batch.batch["attention_mask"].sum(-1).tolist(),
                               images_seqlens=[])
        trainer.global_steps += 1
        with pytest.raises(RuntimeError, match="stale"):
            trainer._compute_old_log_prob(batch)
        trainer.global_steps = step
        actual, _ = trainer._compute_old_log_prob(batch)
        reference, _ = type(trainer)._compute_old_log_prob(trainer, batch)
        assert torch.equal(actual.batch["old_log_probs"], reference.batch["old_log_probs"])
        with pytest.raises(RuntimeError, match="reused"):
            trainer._compute_old_log_prob(batch)
        proof = df.verify_receipt(trainer.folder, "run", step=step, optimized_dual=True)
        assert proof["weight_step"] == step-1
        with pytest.raises(RuntimeError):
            df.verify_receipt(trainer.folder, "run", step=step)
    path = trainer.folder / f"dual_forward_{start+2}.json"
    write(path, read(trainer.folder / f"dual_forward_{start+1}.json"))
    with pytest.raises(RuntimeError, match="evidence"):
        df.verify_receipt(trainer.folder, "run", step=start+2, optimized_dual=True)


@pytest.mark.parametrize("change", [dict(optimized_dual=1), dict(dual_recovery=True), dict(dual_training=False),
                                    dict(fast_validation=False), dict(segment_limit=56), dict(segment_start=60)])
def test_reject_conflicting_modes(probe, change):
    trainer = probe[0]
    production(trainer, "b", 85)
    trainer.config.mopd.update(change)
    with pytest.raises(RuntimeError):
        df.install(trainer)


def test_shared_reward_after_each_teacher_sleep(tmp_path):
    start, end = 95, 97
    r = router(start=start)
    devices = [(str(i // 8), str(i % 8)) for i in range(16)]
    workers = [dict(rank=i, buffers=2, threads=1, reserved_gib=.3) for i in range(8)]
    events = [dict(event="VERIFIED", stage="joint_placement", nodes=2, auxiliary_ranks=[2]*4+[3]*4,
                   **top.check_placement(devices, devices[8:], 2, optimized_dual=True)),
              dict(event="VERIFIED", stage="reward_replica", devices=devices[8:])]

    async def generate():
        for step in range(start, end+1):
            if step > start:
                events.append(await draw(r, step, False))
                write(tmp_path / f"update_{step}.json", dict(identity="test", step=step, domains={
                    d: dict(prompts=512, response_tokens=3*512) for d in DOMAINS}))
                events.extend(dict(event="FINISH", stage=stage) for stage in
                              ("student_sleep", "teachers_wake", "teachers_sleep"))
                events.append(dict(event="VERIFIED", stage="shared_reward_ready", step=step))
            events.append(dict(event="VERIFIED", stage="shared_reward_idle", step=step, workers=workers))
            write(tmp_path / f"sync_{step}.json", dict(identity="test", status="PASS", step=step, replicas=4))
            events.append(dict(event="VERIFIED", stage="joint_versions", step=step,
                               versions=[[i, step] for i in range(4)]))

    asyncio.run(asyncio.wait_for(generate(), 20))

    def verify(rows, **changes):
        (tmp_path / "phase_events.jsonl").write_text("".join(json.dumps(row)+"\n" for row in rows))
        top.verify_trace(tmp_path, "test", start, end, nodes=2, training=True, fast_validation=True,
                         **{**dict(dual_training=True, optimized_dual=True), **changes})

    verify(events)
    verify(events[:-1], sync_end=end-1)
    for bad in (dict(dual_training=False), dict(optimized_dual=False), dict(optimized_dual=1)):
        with pytest.raises(Error):
            verify(events, **bad)
    for bad in [events[:-1], events[:2]+events[3:], events[:-4]+[events[-3],events[-4]]+events[-2:],
                events[:-2]+[dict(events[-2],workers=workers[:-1]),events[-1]],
                events[:-2]+[events[-9],events[-1]]]:
        with pytest.raises(Error):
            verify(bad)


@pytest.mark.parametrize("arm,start", [("a", 95), ("b", 85)])
def test_trainer_reuses_parallel_workers_across_save_and_validation(monkeypatch, tmp_path, arm, start):
    from contextlib import nullcontext
    from types import SimpleNamespace as NS
    from omegaconf import OmegaConf
    from direct_verl import trainer as tr, scale_reward, scale_scoring

    events = []
    monkeypatch.setenv("D4_MOPD_ATTEMPT", "run")
    monkeypatch.setattr(tr.MOPDTrainer, "init_workers", lambda self: None)
    monkeypatch.setattr(tr.MOPDTrainer, "_load_checkpoint", lambda self: setattr(self, "global_steps", start))
    monkeypatch.setattr(tr.MOPDTrainer, "_validate", lambda self: events.append(("validate", self.global_steps)))
    monkeypatch.setattr(tr.MOPDTrainer, "_save_checkpoint", lambda self: events.append(("save", self.global_steps)))
    monkeypatch.setattr(tr, "require_save_headroom", lambda folder: None)
    monkeypatch.setattr(tr, "check_batch", lambda *a, **kw: {})
    monkeypatch.setattr(tr, "domain_kl", lambda *a: {})
    monkeypatch.setattr(df, "install", lambda self: events.append("forward"))
    monkeypatch.setattr(scale_reward, "init_replica", lambda self: events.append("reward"))
    monkeypatch.setattr(tr.RayPPOTrainer, "_update_actor", lambda *a: pytest.fail("serial path"))

    def attach(batch, tokenizer, manifest, folder, step):
        batch.batch["influence_reward"] = torch.ones(2048)
        return {"step": step}

    def parallel(self, batch):
        step = self.global_steps
        assert not batch.batch["di_probe"].any() and batch.batch["di_step"].tolist() == [step]*2048
        events.append(("parallel", step))
        metrics = dict(step=step, verified=1, optimizer_steps=1, scheduler_steps=1, world_size=8,
                       probe=0, scale_optimized_dual=1, scale_training=1)
        metrics.update({"influence_"+d: 1. for d in DOMAINS})
        return NS(meta_info={"metrics": {"grad_norm": 1., **{tr.engine.PREFIX+k: v for k, v in metrics.items()}}})

    monkeypatch.setattr(scale_scoring, "attach_rewards", attach)
    monkeypatch.setattr(scale_reward, "update", parallel)
    state = {"sha256": "resumed"}
    write(tmp_path / f"checkpoints/global_step_{start}/direct.json", {"sampler": state})
    tau = .25 if arm == "a" else 0.
    sampler = NS(identity="s", cursor=start*2048, pending_ids=[], counts={}, tau=tau, ratios=dict.fromkeys(DOMAINS,.25),
                 load_state_dict=lambda x: None, state_dict=lambda: state, commit=lambda step, influence: {})

    class Loader:
        def __len__(self):
            return 200

    t = tr.Trainer.__new__(tr.Trainer)
    t.train_dataloader = Loader()
    t.train_dataloader.sampler, t.train_dataloader.num_workers = sampler, 0
    t.tokenizer, t.total_training_steps, t.mopd_started = object(), 200, 0
    t.phase_runtime = NS(assert_training_ready=lambda: None, recorder=NS(stage=lambda *a, **kw: nullcontext()))
    t.checkpoint_manager = NS(replicas=range(4), update_weights=lambda step: events.append(("sync", step)))
    t.config = OmegaConf.create(dict(
        trainer=dict(default_local_dir=str(tmp_path / "checkpoints"), val_before_train=False, test_freq=10),
        mopd=dict(run_dir=str(tmp_path), scale_nodes=2, direct_tau=tau, effective_spec={}, identity="run",
                  execution_profile=tr.topology.PROFILE, sampler_identity="s", manifest_path="manifest")))
    production(t, arm, start)
    t.init_workers()
    t._load_checkpoint()
    t.checkpoint_manager.update_weights(start)
    assert events == ["forward", "reward", ("sync", start)]
    for step in range(start+1, start+7):
        sampler.cursor, t.global_steps = step*2048, step
        batch = NS(non_tensor_batch={"data_source": list(DOMAINS)*512}, reorder=lambda order: None,
                   batch=dict(token_level_rewards=torch.zeros(2048), attention_mask=torch.ones((2048, 2))))
        t._update_actor(batch)
        assert events[-1] == ("parallel", step)
        if step % 5 == 0:
            t._save_checkpoint()
            assert events[-1] == ("save", step)
        t.checkpoint_manager.update_weights(step)
        assert read(t.folder / f"sync_{step}.json")["replicas"] == 4
        if step % 10 == 0:
            t._validate()
            assert events[-1] == ("validate", step)
        assert read(t.folder / f"update_{step}.json")["direct"]["metrics"]["scale_optimized_dual"] == 1
    assert events.count("forward") == events.count("reward") == 1
    assert events[-3:] == [("validate", start+5), ("parallel", start+6), ("sync", start+6)]
