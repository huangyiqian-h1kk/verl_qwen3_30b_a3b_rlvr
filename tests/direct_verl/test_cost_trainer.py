"""Read-only restore, timing boundaries and paired-vs-cycle receipt tests."""
from contextlib import nullcontext
import os
from pathlib import Path
import random
import sys
from types import SimpleNamespace as Obj

import numpy as np
from omegaconf import OmegaConf
import pytest
import torch

from d4_mopd import checkpoints
from d4_mopd.spec import load_spec
from d4_teachers.common import read, write
from direct_verl import cost_sampler as cs

sys.path.append(os.environ.get("D4_MOPD_VERL_SRC", str(Path(__file__).resolve().parents[3] / "upstream_verl")))


def configuration(root, case="vanilla"):
    folder = root / "cost" / "attempts" / "try1"
    folder.mkdir(parents=True, exist_ok=True)
    ck = root / "other/global_step_170"
    ck.mkdir(parents=True, exist_ok=True)
    write(root / "other/manifest.json", dict(identity="original"))
    mode = case + "_probe" if case in cs.PROBES else "native"
    conf = OmegaConf.create(dict(
        mopd=dict(cost_case=case, cost_method=mode, cost_checkpoint=str(ck),
                  manifest_path=str(root / "other/manifest.json"), effective_spec=load_spec(),
                  segment_start=170, segment_limit=174 if case in cs.PROBES else 180,
                  run_dir=str(root / "cost"), identity="cost", qualification=False, test_checkpoint=None),
        trainer=dict(save_freq=-1, test_freq=-1, val_before_train=False, val_only=False,
                     del_local_ckpt_after_load=False, default_local_dir=str(root / "cost/checkpoints"),
                     total_training_steps=200),
        data=dict(train_batch_size=2048), actor_rollout_ref=dict(rollout=dict(n=1))))
    return conf, folder, ck


@pytest.mark.parametrize("change", ["save_freq", "test_freq", "val_before_train", "del_local_ckpt_after_load",
                                    "val_only", "rollout_data_dir", "total_training_steps"])
def test_refuse_unsafe_settings(tmp_path, change):
    from direct_verl import cost_trainer as tr
    cfg, folder, src = configuration(tmp_path)
    tr.guard(cfg, folder)
    cfg.trainer[change] = 1
    with pytest.raises(RuntimeError):
        tr.guard(cfg, folder)
    for action in (tr.Trainer._save_checkpoint, tr.Trainer._validate, tr.Trainer._prune_checkpoints):
        with pytest.raises(RuntimeError):
            action(None)


def test_load_and_run_native_through_tenth_sync_then_actual_lookahead(tmp_path, monkeypatch):
    from direct_verl import cost_trainer as tr, cost_engine, cost_topology

    rows = [dict(domain=d, sample_id=f"{d}-{i}", mopd_split="train") for d in cs.DOMAINS for i in range(10000)]
    cfg, folder, src = configuration(tmp_path)
    t = tr.Trainer.__new__(tr.Trainer)
    t.config, t.folder, t.mode = cfg, folder, "native"
    t.plan = cs.CostSampler(rows, load_spec(), None, None, "vanilla")
    actor = src / "actor"
    actor.mkdir()
    (src / "data.pt").write_text("do not unpickle or overwrite")
    torch.save(dict(random=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state()),
               src / "driver.pt")
    (actor / "rank").write_text("model")
    write(actor / "ckpt_contents.json", dict(framework="megatron", global_step=170, world_size=8,
          contents={k:dict(path="rank") for k in ("model", "optimizer", "lr_scheduler", "rng_state")}))
    proof = checkpoints.commit(src, "original", "domain_mix", 170, t.plan.mix.identity)
    calls = []
    t.phase_runtime = Obj(assert_training_ready=lambda:None, recorder=Obj(stage=lambda *a, **kw:nullcontext()))
    t.actor_rollout_wg = Obj(load_checkpoint=lambda path, del_local_after_load:
                             calls.append(("load", path, del_local_after_load)))
    t.checkpoint_manager = Obj(replicas=range(4), update_weights=lambda step:calls.append(("sync", step)))
    t.async_rollout_manager = Obj(generate_sequences=lambda batch:calls.append(("gen", t.global_steps)))
    t._install_clocks()
    t._load_checkpoint()
    assert read(folder / "resume.json")["sampler_step"] == 170
    assert calls == [("load", str(actor), False)]
    assert checkpoints.inventory(src) == proof["contents"]
    with pytest.raises(RuntimeError):
        t._load_checkpoint()
    t.checkpoint_manager.update_weights(170)
    monkeypatch.setattr(cost_topology, "score", lambda *a:None)

    def update(trainer, batch, mode, rewards):
        calls.append(("update", trainer.global_steps))
        assert mode == "native" and rewards is None
        return {"actor/grad_norm":[.2]}

    monkeypatch.setattr(cost_engine, "update", update)
    monkeypatch.setattr(tr, "domain_kl", lambda *_:pytest.fail("Vanilla must skip the D3 signal"))
    inputs = torch.ones((2048, 1), dtype=torch.long)
    for step in range(171, 182):
        t.global_steps = step
        indices = list(cs.islice(iter(t.plan.sampler), cs.BATCH))
        ids = [dict(sample_id=rows[i]["sample_id"]) for i in indices]
        domains = [rows[i]["domain"] for i in indices]
        batch = Obj(meta_info=dict(global_steps=step),
                    non_tensor_batch=dict(extra_info=ids, data_source=domains),
                    batch=dict(prompts=inputs, response_mask=inputs, responses=inputs,
                               old_log_probs=inputs.float(), token_level_rewards=inputs * 0,
                               teacher_ids=torch.ones((2048,2,1), dtype=torch.long),
                               teacher_logprobs=torch.ones((2048,2,1))))
        if step == 181:
            with pytest.raises(tr.Boundary):
                t.async_rollout_manager.generate_sequences(batch)
            break
        t.async_rollout_manager.generate_sequences(batch)
        t._update_actor(batch)
        t.checkpoint_manager.update_weights(step)
    assert calls[1] == ("sync",170)
    assert calls[2:] == [(task, i) for i in range(171,181) for task in ("gen", "update", "sync")]
    report = tr.summary(folder, cfg.mopd, t.windows, t.endpoint)
    assert report["response_tokens"] == 20480
    assert report["node_hours"] == report["seconds"] * 2 / 3600
    assert report["seconds"] == pytest.approx(sum(w["seconds"] for w in t.windows))
    assert report["endpoint"]["sampler_step"] == 181
    assert not (folder / "update_181.json").exists()
    assert not (tmp_path / "cost/checkpoints").exists()


@pytest.mark.parametrize("case", cs.PROBES)
def test_summary_omits_warmup_and_checks_paired_measurements(tmp_path, case):
    from direct_verl import cost_trainer as tr
    cfg, folder, _ = configuration(tmp_path, case)
    windows = []
    for step in range(171, 175):
        windows.append(dict(step=step, start_ns=step*10**9, end_ns=(step+1)*10**9))
        write(folder / f"update_{step}.json", dict(
            identity="cost", step=step, optimizer_updates_per_rollout_batch=1,
            metrics={f"actor/direct/cost_{name}_seconds":step / 1000
                     for name in ("native", "grouped", "serial", "split")},
            domains={d:dict(response_tokens=10000, prompts=512) for d in cs.DOMAINS}))
    report = tr.summary(folder, cfg.mopd, windows, {"model_step":175})
    assert report["seconds"] == 3 and report["response_tokens"] == 120000
    assert report["native_seconds"] == [.172, .173, .174]
    assert ("split_seconds" in report) == (case == "dual")
    windows[1]["start_ns"] += 1
    with pytest.raises(RuntimeError, match="boundaries"):
        tr.summary(folder, cfg.mopd, windows, {"model_step":175})


def test_segmented_timing_excludes_restore_and_saves(tmp_path):
    from direct_verl import cost_trainer as tr
    cfg, f, _ = configuration(tmp_path)
    windows = []
    for step in range(171, 181):
        # Intentionally unrelated monotonic epochs on the two hosts.
        start = (step + (100000 if step <=175 else 0))*10**9
        windows.append(dict(step=step, attempt="first" if step<=175 else "second",
                            draw=step, next_draw=step+1, resumed_from=170 if step<=175 else 175,
                            start_ns=start, end_ns=start+10**9, excluded_save_ns=5*10**8 if step==175 else 0))
        write(f/f"update_{step}.json", dict(identity="cost",step=step,optimizer_updates_per_rollout_batch=1,
              domains={d:dict(response_tokens=10000,prompts=512) for d in cs.DOMAINS}))
    result = tr.summary(f, cfg.mopd, windows, {"model_step":181})
    assert result["segmented"] and result["seconds"]==9.5 and result["excluded_save_seconds"]==.5
    windows[5]["draw"] = 177
    with pytest.raises(RuntimeError,match="boundaries"):
        tr.summary(f, cfg.mopd, windows, {"model_step":181})
