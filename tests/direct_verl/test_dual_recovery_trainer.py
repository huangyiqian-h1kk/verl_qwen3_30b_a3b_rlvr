"""A single isolated A55 validation, parallel Direct update and publication, no save."""
from contextlib import nullcontext
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace as Obj

import pytest

from d3_mopd.curriculum import digest as sampler_digest
from d4_mopd import DOMAINS, checkpoints
from d4_mopd.metrics import source_metrics, SELECTION_KEY
from d4_teachers.common import digest, read, write
from direct_verl import gol_guard, receipts, scale_scoring, scale_topology
from direct_verl.sampler import probabilities

sys.path.append(os.environ.get("D4_MOPD_VERL_SRC", str(Path(__file__).resolve().parents[3]/"upstream_verl")))


def validation(folder):
    path = folder / "validation_generations" / "55.jsonl"
    path.parent.mkdir(parents=True)
    rows = [dict(mopd_domain=d, mopd_source="deepmath_l8" if d == "math" and i < 128 else d,
                 mopd_sample_id=d+str(i), score=.5, reward=.5, acc=.5, input="p", output="r", gts="a",
                 step=55, parse_error=0, verifier_timeout=0, verifier_repaired=0, verifier_retry_count=0)
            for d in DOMAINS for i in range(256)]
    path.write_text("".join(json.dumps(r)+"\n" for r in rows))
    write(folder/"manifest.json", {"data_summary": {"validation": {
        "ids_sha256": digest([r["mopd_sample_id"] for r in rows])}}})
    return source_metrics({k:[r[k] for r in rows] for k in (
        "mopd_domain", "mopd_source", "mopd_sample_id", "reward")})


def test_recovery_uses_fast_scoring_parallel_actor_and_stops_after_sync(tmp_path, monkeypatch):
    import torch
    from omegaconf import OmegaConf
    from direct_verl import trainer as tr, scale_reward
    root, folder = tmp_path, tmp_path/"attempts/trial"
    monkeypatch.setenv("D4_MOPD_ATTEMPT", "trial")
    monkeypatch.setattr(tr.MOPDTrainer, "init_workers", lambda self: None)
    from direct_verl import dual_forward
    init = []
    monkeypatch.setattr(scale_reward, "init_replica", lambda obj: init.append(("reward",obj)))
    monkeypatch.setattr(dual_forward, "install", lambda obj: init.append(("forward",obj)))
    monkeypatch.setattr(tr.RayPPOTrainer, "_validate", lambda self: validation(self.folder))
    sampler = Obj(identity="sampler", state_dict=lambda: {"sha256":"before"}, cursor=56*2048,
                  pending_ids=[], counts={}, commit=lambda *args: {})
    class Loader:
        def __len__(self):
            return 200
    trn = tr.Trainer.__new__(tr.Trainer)
    trn.tokenizer = object()
    trn.train_dataloader = Loader()
    trn.train_dataloader.sampler = sampler
    trn.train_dataloader.num_workers = 0
    trn.val_dataloader, trn.val_dataset, trn._dump_futures = [1], range(1024), []
    trn.total_training_steps, trn.global_steps, trn.mopd_loaded_step = 200, 55, 55
    trn.mopd_started, trn.expected_cursor = time.monotonic(), 55*2048
    trn.config = OmegaConf.create(dict(
        trainer=dict(validation_data_dir=str(folder/"validation_generations")),
        mopd=dict(run_dir=str(root), scale_nodes=2, dual_recovery=True, effective_spec={}, identity="run",
                  direct_arm="a", arm="direct_a", segment_start=55, segment_limit=56,
                  manifest_path=str(folder/"manifest.json"), execution_profile="joint", sampler_identity="sampler")))
    trn.phase_runtime = Obj(assert_training_ready=lambda: None, recorder=Obj(stage=lambda *a, **kw:nullcontext()))
    syncs = []
    trn.checkpoint_manager = Obj(replicas=range(4), update_weights=syncs.append)
    trn.init_workers()
    assert init == [("forward",trn), ("reward",trn)]
    trn.checkpoint_manager.update_weights(55)
    assert trn._validate()[SELECTION_KEY] == .5
    assert not (root/"validation").exists() and not (root/"best_validation.json").exists()
    with pytest.raises(RuntimeError, match="Unexpected dual recovery validation"):
        trn._validate()
    with pytest.raises(RuntimeError, match="never save"):
        trn._save_checkpoint()
    monkeypatch.setattr(tr,"check_batch",lambda *a, **kw: {})
    monkeypatch.setattr(tr,"domain_kl",lambda *a: {})
    calls = []
    def attach(batch, *args):
        calls.append("frozen_scores")
        batch.batch["influence_reward"] = torch.ones(2048)
        return {}
    monkeypatch.setattr(scale_scoring,"attach_rewards",attach)
    def update(self, batch):
        assert not batch.batch["di_probe"].any() and batch.batch["di_step"].tolist()==[56]*2048
        calls.append("parallel")
        info = dict(step=56, verified=1, optimizer_steps=1, scheduler_steps=1, world_size=8, probe=0)
        info.update({"influence_"+d:1. for d in DOMAINS})
        return Obj(meta_info={"metrics":{"grad_norm":1., **{tr.engine.PREFIX+k:v for k,v in info.items()}}})
    monkeypatch.setattr(scale_reward, "update", update)
    batch = Obj(non_tensor_batch={"data_source":list(DOMAINS)*512}, reorder=lambda order: None,
                batch=dict(token_level_rewards=torch.zeros(2048), attention_mask=torch.ones((2048,2))))
    trn.global_steps = 56
    trn._update_actor(batch)
    assert calls==["frozen_scores", "parallel"]
    with pytest.raises(tr.Boundary):
        trn.checkpoint_manager.update_weights(56)
    assert syncs==[55,56] and read(folder/"sync_56.json")["replicas"]==4
    assert not (root/"checkpoints").exists()


def test_dual_proof_checks_restoration_and_forbids_another_save(tmp_path, monkeypatch):
    root, folder = tmp_path, tmp_path/"attempts/trial"
    checkpoint = root/"checkpoints/global_step_55"
    req = dict(root=str(root), folder=str(folder), dual_recovery=True, fast_validation=True, queue="spot",
               arm="a", tau=.25, identity="run", nodes=2, start=55, limit=56, sampler_identity="sampler",
               manifest=str(folder/"manifest.json"))
    from direct_verl import dual_forward, scale_engine
    monkeypatch.setattr(dual_forward,"verify_receipt",lambda *a: None)
    monkeypatch.setattr(receipts,"request_nodes",lambda r: r["nodes"])
    monkeypatch.setattr(scale_scoring,"verify_receipt",lambda *a: None)
    def trace(*args, **kwargs):
        assert kwargs==dict(nodes=2,training=True,fast_validation=True,dual_recovery=True)
    monkeypatch.setattr(scale_topology,"verify_trace",trace)
    write(checkpoint/"actor/ckpt_contents.json", dict(framework="megatron", global_step=55, world_size=8,
          contents={k:dict(path="state") for k in ("model", "optimizer", "lr_scheduler", "rng_state")}))
    for name in ("actor/state","driver.pt","data.pt"):
        (checkpoint/name).write_bytes(b"state")
    ratios = dict(zip(DOMAINS,[.1,.2,.3,.4]))
    target = probabilities(ratios, req["tau"])
    target = {d: v / sum(target.values()) for d, v in target.items()}
    entry = dict(influence=ratios,ordered_ids="ids")
    def sampler(step):
        data = dict(cursor=step*2048,identity="sampler",history=[entry]*step,ratios=target,
                    ema=ratios,scores=ratios,windows=[],next_refresh=step+1)
        return dict(cursor=step*2048,identity="sampler",sha256=sampler_digest(data),state_json=json.dumps(data))
    before, after = sampler(55), sampler(56)
    write(checkpoint/"direct.json",dict(step=55, identity="run", loaded_step=45, sampler=before))
    checkpoints.commit(checkpoint,"run","direct_a",55,"sampler",45)
    write(folder/"resume.json",dict(identity="run",step=55,checkpoint=str(checkpoint),
                                    model_optimizer_scheduler_rng_and_loader=True))
    replay = dict(identity="run",step=55,sampler=before["sha256"],ratios=target)
    write(folder/"curriculum_resume.json",replay)
    row = dict(identity="run", arm="direct_a", step=55, status="PASS", dual_recovery=True, split="validation",
               sampler=before["sha256"], metrics=validation(folder), seconds=1.)
    write(folder/"validation_55.json",row)
    rows = [dict(uid=str(i), sample_id=str(i), domain=DOMAINS[i%4],step=56) for i in range(2048)]
    verifier = dict(status="PASS",step=56,rows=2048, domain_means=ratios, records_sha256=digest(rows),
                    gol_policy=gol_guard.POLICY, gol_source_sha256=gol_guard.SOURCE_SHA,gol_recoveries=0)
    write(folder/"influence_verifier/step_56/scores.json",dict(records=rows,summary=verifier))
    actor = dict(step=56,probe=0,world_size=8,verified=1,optimizer_steps=1,scheduler_steps=1,preclip_norm=1,
                 direct_reinforce_seconds=1,direct_restore_seconds=1,load_optimizer_seconds=1,adam_seconds=1)
    for d in DOMAINS:
        actor["direct_"+d+"_seconds"]=1
        actor["prompts_"+d]=512
        actor["influence_"+d]=ratios[d]
    actor.update(scale_training=0,scale_baseline=1,scale_dual_recovery=1,scale_reference_seconds=10,
                 scale_comparison_seconds=.5,serial_reinforce_seconds=1,scale_transport_verified=1,
                 scale_reward_world=8,scale_reward_optimizer_steps=0,scale_reward_scheduler_steps=0,
                 scale_weight_step=55,bank_bytes_per_node=100,scale_weight_bytes=50,scale_reward_bytes=100,
                 scale_sync_seconds=1,scale_receive_seconds=2,scale_reward_seconds=2,scale_mopd_seconds=2,
                 scale_overlap_seconds=1,scale_reward_peak_gib=128,**dict.fromkeys(scale_engine.LIMITS,0.))
    actor.update({"serial_"+d+"_seconds":1 for d in DOMAINS})
    obs = dict(step=56, **entry, counts=dict.fromkeys(DOMAINS,512), kl=ratios, ratios=target, next_ratios=target,
               jittered_ratios=target, diagnostic=dict(updated=True,tau=req["tau"],ema=ratios))
    update = dict(identity="run",step=56,curriculum=obs,optimizer_updates_per_rollout_batch=1,
                  sample_ids_sha256=digest(sorted(r["sample_id"] for r in rows)),
                  verifier=verifier,direct=dict(metrics=actor,influence=ratios,status="PASS"))
    write(folder/"update_56.json",update)
    write(folder/"result.json",dict(status="PASS",step=56,start=55,identity="run",
          physical_gpu_memory=dict(nodes=[dict(devices=list(range(8)))]*2)))
    write(folder/"driver_done.json",dict(identity="run",step=56,start=55,sampler=after["sha256"],
                                          sampler_after=after,dual_recovery=True))
    receipts.verify_pass(req)
    for change in [dict(tau=0), dict(arm="b"), dict(queue="reserved"), dict(start=50)]:
        with pytest.raises(RuntimeError):
            receipts.verify_pass(dict(req, **change))
    with pytest.raises(RuntimeError,match="calibrated"):
        receipts.verify_pass(dict(req, tau=.125))
    with pytest.raises(RuntimeError,match="serial"):
        receipts._verify_serial({"metrics":dict(actor,scale_baseline=0)},obs,verifier,rows)
    with pytest.raises(RuntimeError,match="scores"):
        receipts.verify_recovery_validation(folder,dict(row,metrics={SELECTION_KEY:.3}),req["manifest"],
                                            "run",before["sha256"])
    write(folder/"curriculum_resume.json",dict(replay,sampler="bad"))
    with pytest.raises(RuntimeError,match="curriculum"):
        receipts.verify_pass(req)
    write(folder/"curriculum_resume.json",replay)
    (root/"checkpoints/global_step_56").mkdir()
    with pytest.raises(RuntimeError,match="artifact"):
        receipts.verify_pass(req)


@pytest.mark.parametrize("diagnostic", [False, True])
def test_off_cadence_resume_enables_private_validation_only(tmp_path, monkeypatch, diagnostic):
    from omegaconf import OmegaConf
    from direct_verl import trainer as tr

    def parent_restore(self):
        self.mopd_loaded_step = self.global_steps = 55
        self.config.trainer.val_before_train = False

    monkeypatch.setattr(tr.MOPDTrainer, "_load_checkpoint", parent_restore)
    trn = tr.Trainer.__new__(tr.Trainer)
    trn.config = OmegaConf.create(dict(
        trainer=dict(default_local_dir=str(tmp_path), val_before_train=True, test_freq=10),
        mopd=dict(dual_recovery=diagnostic, direct_arm="a", direct_tau=.25, identity="run",
                  segment_start=55, segment_limit=56 if diagnostic else 200)))
    trn.folder = tmp_path/"trial"
    write(tmp_path/"global_step_55/direct.json", dict(sampler={"sha256": "before"}))
    restored = []
    trn.sampler = Obj(load_state_dict=restored.append, state_dict=lambda: {"sha256":"before"},
                      tau=.25, cursor=55*2048, ratios=dict.fromkeys(DOMAINS,.25))
    trn._load_checkpoint()
    assert trn.config.trainer.val_before_train is diagnostic
    assert restored == [{"sha256": "before"}]
    assert read(trn.folder/"curriculum_resume.json")["step"] == 55
    if diagnostic:
        trn.sampler.tau = 0
        with pytest.raises(RuntimeError, match="A55 curriculum"):
            trn._load_checkpoint()
