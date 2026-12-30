"""Initial weights, one Direct A draw, seven projections and no optimizer step."""
import asyncio
from contextlib import nullcontext
import os
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from d4_mopd import DOMAINS
from d4_mopd.phase_runtime import FIELDS, sequence_digest
from d4_mopd.spec import load_spec
from d4_teachers.common import read
from direct_verl import engine, p01_rollout as cache, plan, scale_engine as wire
from direct_verl import scale_reward, scale_rollout, scale_scoring, scale_topology


@pytest.fixture
def zero(tmp_path, monkeypatch):
    root = tmp_path / "diagnostics" / ("direct_pack0_" + "f"*40) / "a0"
    root.mkdir(parents=True)
    monkeypatch.setenv("DIRECT_P01_DIR", str(root))
    monkeypatch.setenv("DIRECT_P01_CASE", "a0")
    monkeypatch.setenv("D4_MOPD_ATTEMPT", "test")
    monkeypatch.syspath_prepend(os.environ.get("D4_MOPD_VERL_SRC",
                                str(Path(__file__).resolve().parents[3] / "upstream_verl")))
    return root


def test_zero_dispatch_and_budgets(zero, monkeypatch):
    from d4_mopd.preflight import validate_native_config
    import verl
    m = dict(spec=load_spec(), verl_src=str(Path(verl.__file__).parents[1]), max_prompt_tokens=4096,
             data={s: [str(zero / (s + ".parquet"))] for s in ("train", "validation", "test")},
             student={"path": "student"}, teachers={d: {"path": d} for d in DOMAINS},
             manifest_path=str(zero / "manifest.json"), identity="original")
    req = dict(start=0, limit=1, p01="a0", nodes=2, arm="a", stage="diagnostic", tau=.1,
               root=str(zero), folder=str(zero / "attempts" / "test"), identity="original",
               fast_validation=True, optimized_dual=True, dual_training=True, upstream="x", sampler_identity="s")
    monkeypatch.setattr(plan, "allocation", lambda r: (2, 3))
    with scale_topology.install():
        cfg = plan.compose(m, req)
        assert validate_native_config(cfg)["student_gpus"] == 8
    assert cfg.trainer.test_freq == cfg.trainer.save_freq == -1 and not cfg.trainer.val_before_train
    assert cfg.data.train_batch_size == 2048 and cfg.actor_rollout_ref.rollout.n == 1
    assert cfg.actor_rollout_ref.rollout.max_model_len == 65536
    assert scale_topology._resume_means(cfg.mopd) == {}
    schedule = scale_reward._schedule(cfg.mopd)
    assert schedule == ("optimized_a", 0, 1)
    scale_reward._begin(NS(), schedule, 1)
    router = scale_rollout.SlotRouter(range(4), 0, {}, 1024, True, dual_training=True)
    router.begin(1, 0, list(DOMAINS)*512)
    assert router.version == 0 and not router.validation
    assert not scale_rollout.dual_training_start(0, "b")
    monkeypatch.delenv("DIRECT_P01_CASE")
    assert not scale_rollout.dual_training_start(0)
    with pytest.raises(RuntimeError):
        scale_reward._begin(NS(), schedule, 1)


def test_generate_zero_then_reuse_rows_and_teacher_scores(zero, monkeypatch):
    assert not cache._h35() and wire.h35_active(1) and not wire.h35_active(11)
    assert cache.DRAWS["a0"] == "7cac1bf5d8150c19acba77ac1895964db3a3c51081b6192d5cc666ae9c961776"
    monkeypatch.setattr(cache, "BATCH", 1)
    monkeypatch.setitem(cache.DRAWS, "a0", cache.digest(["id0"]))
    args = ([14], dict(temperature=1., top_p=1., top_k=-1, repetition_penalty=1., max_tokens=5),
            0, dict(domain="math", source="math", split="train", sample_id="id0"))
    item = NS(stop_reason="completed", extra_fields=dict.fromkeys(cache.VERSIONS, 0), token_ids=[11, 12],
              log_probs=[-.2, -.5], routed_experts=np.tile(np.arange(8), (2, 48, 1)), num_preempted=0)
    client = NS(generate=AsyncMock(return_value=item), restore_p01=AsyncMock())
    result = asyncio.run(cache.generate(client, "first", *args))
    assert result.extra_fields["p01_cache_hit"] == 0
    meta = {"p01_cache_row": [0], "p01_cache_sha": [result.extra_fields["p01_cache_sha"]],
            "p01_cache_hit": [0], "data_source": ["math"], "extra_info": [args[-1]],
            FIELDS[2]: [sequence_digest([14, 11, 12])], FIELDS[3]: [1], FIELDS[4]: [2]}
    data = dict(prompts=torch.tensor([[14]]), teacher_ids=torch.tensor([14, 11, 12], dtype=torch.int32).view(1,3,1),
                teacher_logprobs=-torch.arange(3).float().view(1,3,1), old_log_probs=torch.tensor([[-.3,-.4]]),
                influence_reward=torch.tensor([1.]))
    batch = NS(batch=data, non_tensor_batch=meta)
    cache.attach_rows(batch, 1)
    folder = zero / "rollout"
    before = {f.name: (f.stat().st_ino, f.read_bytes()) for f in folder.iterdir()}
    assert read(folder / "complete.json")["step"] == 1
    result = asyncio.run(cache.generate(client, "restart", *args))
    assert result.extra_fields["p01_cache_hit"] == 1 and cache.read_row(0)["version"] == 0
    client.generate.assert_awaited_once()
    client.restore_p01.assert_awaited_once_with("restart",0,[14],dict(args[1],logprobs=True),2,0)
    meta["p01_cache_hit"] = [1]
    data.pop("p01_row")
    data["teacher_logprobs"].zero_()
    cache.attach_rows(batch, 1)
    assert data["teacher_logprobs"].flatten().tolist() == [0., -1., -2.]
    assert before == {f.name: (f.stat().st_ino, f.read_bytes()) for f in folder.iterdir()}
    (folder / "0000.bin").unlink()
    with pytest.raises(RuntimeError, match="Missing frozen"):
        asyncio.run(cache.generate(client, "invalid", *args))
    client.generate.assert_awaited_once()


def test_actor_forbids_priming_and_scheduler(zero, monkeypatch):
    monkeypatch.setattr(scale_reward.dist, "get_world_size", lambda: 8)
    native = NS(train_batch=None, to=None, optimizer_step=lambda: pytest.fail("Adam"),
                lr_scheduler_step=lambda: pytest.fail("LR"))
    student = scale_reward.Student(native, 1, None, training=True, optimized_dual=True)
    assert not student.priming and not student.reference
    with pytest.raises(RuntimeError):
        student.optimizer_step()
    student.details.update(h35_no_update=1)
    assert student.scheduler_step() is None
    assert student.details["optimizer_steps"] == student.details["scheduler_steps"] == 0


def test_metric_guards(zero):
    from test_spot2_reward import metrics
    m = metrics(1)
    m.pop("adam_seconds")
    m.pop("load_optimizer_seconds")
    m.update(h35_no_update=1, h35_natural_norm=.6, optimizer_steps=0, scheduler_steps=0)
    m.update({"prompts_" + d: 512 for d in DOMAINS})
    assert wire.verify_metrics(m, 1, training=True, optimized_dual=True)
    for bad in (dict(optimizer_steps=1), dict(scheduler_steps=1), dict(scale_weight_step=1),
                dict(adam_seconds=1.), dict(prompts_math=513, prompts_if=511)):
        with pytest.raises(RuntimeError):
            wire.verify_metrics({**m, **bad}, 1, training=True, optimized_dual=True)


def test_load_zero_and_stop_before_commit(zero, monkeypatch):
    from direct_verl import trainer as tr
    t = tr.Trainer.__new__(tr.Trainer)
    t.config = OmegaConf.create(dict(
        trainer=dict(default_local_dir=str(zero / "checkpoints"), val_before_train=False, test_freq=-1,
                     total_training_steps=200),
        mopd=dict(p01="a0", segment_start=0, segment_limit=1, direct_arm="a", arm="direct_a", run_dir=str(zero),
                  scale_nodes=2, optimized_dual=True, dual_training=True, effective_spec={}, identity="a",
                  manifest_path="m", test_checkpoint=None, qualification=False, sampler_identity="s",
                  execution_profile=tr.topology.PROFILE)))
    sampler = NS(pending_ids=[], counts={}, ratios=dict.fromkeys(DOMAINS, .25), cursor=0, identity="s",
                 state_dict=lambda: {"sha256":"fresh"}, commit=lambda *_:pytest.fail("committed curriculum"))
    class Loader:
        num_workers = 0
        def __len__(self):
            return 200
    t.train_dataloader = Loader()
    t.train_dataloader.sampler = sampler
    t.phase_runtime = NS(assert_training_ready=lambda:None, recorder=NS(stage=lambda *a,**k:nullcontext()))
    t.tokenizer, t.global_steps, t.total_training_steps = object(), 0, 200
    t.checkpoint_manager = NS(replicas=range(4), update_weights=lambda step: {})
    from direct_verl import dual_forward
    monkeypatch.setattr(tr.MOPDTrainer, "init_workers", lambda self: None)
    monkeypatch.setattr(dual_forward, "install", lambda _: None)
    monkeypatch.setattr(scale_reward, "init_replica", lambda _: None)
    t.init_workers()
    t._load_checkpoint()
    res = read(t.folder / "resume.json")
    assert res["step"] == 0 and res["checkpoint"] is None and not res["model_optimizer_scheduler_rng_and_loader"]
    t.checkpoint_manager.update_weights(0)
    assert read(t.folder / "sync_0.json")["replicas"] == 4
    t.global_steps, sampler.cursor = 1, 2048
    sampler.counts, sampler.pending_ids = dict.fromkeys(DOMAINS, 512), list(range(2048))
    monkeypatch.setattr(tr, "check_batch", lambda *a,**kw:{})
    monkeypatch.setattr(tr, "domain_kl", lambda *a:{})
    monkeypatch.setattr(cache, "attach_rows", lambda b, s: b.batch.update(p01_row=torch.arange(2048)))
    monkeypatch.setattr(scale_scoring, "attach_rewards", lambda *a:dict(status="PASS"))
    info = dict(step=1, verified=1, optimizer_steps=0, scheduler_steps=0, world_size=8, probe=0, h35_no_update=1)
    info.update({"influence_" + d: 1. for d in DOMAINS})
    m = {engine.PREFIX+k:v for k,v in info.items()}
    monkeypatch.setattr(scale_reward, "update",lambda *a:NS(meta_info={"metrics":dict(m,grad_norm=.6)}))
    metadata = dict(data_source=list(DOMAINS)*512, extra_info=[dict(source="s", sample_id=i) for i in range(2048)])
    batch = NS(non_tensor_batch=metadata, reorder=lambda i:None, batch=dict(attention_mask=torch.ones(2048, 2),
               influence_reward=torch.ones(2048), token_level_rewards=torch.zeros(2048)))
    with pytest.raises(tr.MeasurementDone):
        t._update_actor(batch)
    assert "di_h35" not in batch.batch and "di_fold" in batch.batch and not batch.batch["di_probe"].any()
    assert read(t.folder / "h35_measurement.json")["optimizer_steps"] == 0
    assert not (t.folder / "update_1.json").exists()
    for call in (t._save_checkpoint, t._validate, lambda: t.checkpoint_manager.update_weights(1)):
        with pytest.raises(RuntimeError):
            call()
    (zero / "checkpoints" / "global_step_10").mkdir(parents=True)
    with pytest.raises(RuntimeError, match="released weights"):
        t._load_checkpoint()
