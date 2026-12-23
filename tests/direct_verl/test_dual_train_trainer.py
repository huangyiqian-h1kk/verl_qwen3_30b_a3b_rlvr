"""Two-node Direct A/B keep training and validation on their normal schedule."""
from contextlib import nullcontext
import os
from pathlib import Path
import sys
from types import SimpleNamespace as NS

import pytest

from d4_mopd import DOMAINS
from d4_mopd.metrics import SELECTION_KEY
from d4_teachers.common import digest, read, write
from direct_verl import gol_guard, plan, receipts, scale_topology, scale_scoring
from direct_verl.control_worker import DUAL_TRAIN_NAMES

sys.path.append(os.environ.get("D4_MOPD_VERL_SRC", str(Path(__file__).resolve().parents[3] / "upstream_verl")))


def request(tmp_path, arm="a"):
    root = tmp_path / (plan.THREE_PREFIX + "test") / arm
    return dict(arm=arm, schema=plan.THREE_SCHEMA, root=str(root), folder=str(root / "attempts" / "attempt"),
                queue="reserved", identity="run", sampler_identity="s", stage="train", nodes=2,
                job_name=DUAL_TRAIN_NAMES[arm], hours=24,
                start=55 if arm == "a" else 80, limit=200, dual_training=True, fast_validation=True, tau=.1)


@pytest.mark.parametrize("arm", ["a", "b"])
def test_train_serial_backward_sync_and_validation(tmp_path, monkeypatch, arm):
    import torch
    from omegaconf import OmegaConf
    from direct_verl import trainer as tr, scale_reward

    monkeypatch.setenv("D4_MOPD_ATTEMPT", "attempt")
    monkeypatch.setattr(tr.MOPDTrainer, "init_workers", lambda self: None)
    monkeypatch.setattr(scale_reward, "init_replica", lambda *a: pytest.fail("unexpected third node"))
    monkeypatch.setattr(scale_reward, "update", lambda *a: pytest.fail("unexpected parallel actor"))
    monkeypatch.setattr(tr.MOPDTrainer, "_validate", lambda self: {"canonical": self.global_steps})
    monkeypatch.setattr(tr.MOPDTrainer, "_save_checkpoint", lambda self: self.global_steps)
    monkeypatch.setattr(tr, "require_save_headroom", lambda folder: None)
    monkeypatch.setattr(tr, "check_batch", lambda *a, **kw: {})
    monkeypatch.setattr(tr, "domain_kl", lambda *a: {})
    calls = []

    def attach(batch, tokenizer, path, folder, step):
        calls.append(("verify", step))
        batch.batch["influence_reward"] = torch.ones(2048)
        return {}

    def update(self, batch):
        step = self.global_steps
        calls.append(("actor", step))
        assert not batch.batch["di_probe"].any() and batch.batch["di_step"].tolist() == [step] * 2048
        info = dict(step=step, verified=1, optimizer_steps=1, scheduler_steps=1, world_size=8, probe=0)
        info.update({"influence_" + d: 1. for d in DOMAINS})
        return NS(meta_info={"metrics": {"grad_norm": 1., **{tr.engine.PREFIX + k: v for k, v in info.items()}}})

    monkeypatch.setattr(scale_scoring, "attach_rewards", attach)
    monkeypatch.setattr(tr.RayPPOTrainer, "_update_actor", update)
    req = request(tmp_path, arm)
    start = req["start"]
    tau = req["tau"] if arm == "a" else 0.0
    state = {"sha256": "restored"}
    write(Path(req["root"]) / f"checkpoints/global_step_{start}/direct.json", dict(sampler=state))
    sampler = NS(identity="s", cursor=start*2048, pending_ids=[], counts={}, tau=tau, ratios=dict.fromkeys(DOMAINS,.25),
                 load_state_dict=lambda x: None, state_dict=lambda: state, commit=lambda step, influence: {})

    class Loader:
        def __len__(self):
            return 200

    def load(self):
        self.global_steps = self.mopd_loaded_step = start
        self.config.trainer.val_before_train = start % 10 == 0

    monkeypatch.setattr(tr.MOPDTrainer, "_load_checkpoint", load)
    t = tr.Trainer.__new__(tr.Trainer)
    t.config = OmegaConf.create(dict(
        trainer=dict(default_local_dir=req["root"] + "/checkpoints", val_before_train=True, test_freq=10),
        mopd=dict(run_dir=req["root"], scale_nodes=2, dual_training=True, fast_validation=True, three_spot=False,
                  arm="direct_" + arm, direct_arm=arm, direct_tau=tau, effective_spec={}, segment_start=start,
                  segment_limit=200, execution_profile=tr.topology.PROFILE, identity="run", sampler_identity="s",
                  manifest_path="manifest")))
    t.train_dataloader = Loader()
    t.train_dataloader.sampler, t.train_dataloader.num_workers = sampler, 0
    t.tokenizer, t.total_training_steps, t.mopd_started = object(), 200, 0
    t.phase_runtime = NS(assert_training_ready=lambda: None, recorder=NS(stage=lambda *a, **kw: nullcontext()))
    t.checkpoint_manager = NS(replicas=range(4), update_weights=lambda step: None)
    t.init_workers()
    t._load_checkpoint()
    assert t.config.trainer.val_before_train == (start % 10 == 0)
    if t.config.trainer.val_before_train:
        assert t._validate() == {"canonical": start}
    for step in (start + 1, start + 2):
        sampler.cursor, t.global_steps = step*2048, step
        batch = NS(non_tensor_batch={"data_source": list(DOMAINS)*512}, reorder=lambda order: None,
                   batch=dict(token_level_rewards=torch.zeros(2048), attention_mask=torch.ones((2048, 2))))
        t._update_actor(batch)
        t.checkpoint_manager.update_weights(step)
        assert read(t.folder / f"sync_{step}.json")["replicas"] == 4
    assert calls == [(name, step) for step in (start + 1, start + 2) for name in ("verify", "actor")]
    t.global_steps = end = (start // 10 + 1) * 10
    assert t._save_checkpoint() == end
    assert t._validate() == {"canonical": end}
    t.checkpoint_manager.replicas = range(6)
    with pytest.raises(RuntimeError, match="four live"):
        t.checkpoint_manager.update_weights(end)
    t.config.mopd.direct_tau = 0.0 if arm == "a" else .1
    with pytest.raises(RuntimeError, match="two-node training segment"):
        tr._dual_training(t.config.mopd)


@pytest.mark.parametrize("arm,first,last", [("a", 55, 60), ("b", 85, 90)])
def test_interrupted_training_checks_serial_updates_and_trace(tmp_path, monkeypatch, arm, first, last):
    req = dict(request(tmp_path, arm), start=first)
    folder = Path(req["folder"])
    expected = dict.fromkeys(DOMAINS, .25)
    write(folder / "curriculum_resume.json", dict(ratios=expected))
    checked = []

    def trace(f, identity, start, end, **options):
        assert f == folder and identity == "run" and (start, end) == (first, last)
        assert options == dict(nodes=2, training=True, dual_training=True, sync_end=last-1, fast_validation=True)

    monkeypatch.setattr(scale_topology, "verify_trace", trace)
    monkeypatch.setattr(scale_scoring, "verify_receipt", lambda f, step: checked.append(step))
    for step in range(first + 1, last + 1):
        rows = [dict(uid=str(i), sample_id=str(i), domain=DOMAINS[i%4], step=step) for i in range(2048)]
        verifier = dict(status="PASS", step=step, rows=2048, domain_means=expected, records_sha256=digest(rows),
                        gol_policy=gol_guard.POLICY, gol_source_sha256=gol_guard.SOURCE_SHA, gol_recoveries=0)
        write(folder / f"influence_verifier/step_{step}/scores.json", dict(records=rows, summary=verifier))
        metrics = dict(step=step, probe=0, world_size=8, verified=1, optimizer_steps=1, scheduler_steps=1,
                       preclip_norm=1, direct_reinforce_seconds=1, direct_restore_seconds=1,
                       load_optimizer_seconds=1, adam_seconds=1)
        for d in DOMAINS:
            metrics["direct_"+d+"_seconds"] = 1
            metrics["prompts_"+d] = 512
            metrics["influence_"+d] = expected[d]
        obs = dict(step=step, influence=expected, counts=dict.fromkeys(DOMAINS, 512), kl=expected, ratios=expected,
                   next_ratios=expected, jittered_ratios=expected, diagnostic=dict(
                       updated=arm == "a" or step % 10 == 0, tau=req["tau"] if arm == "a" else 0))
        record = dict(identity="run", step=step, curriculum=obs, optimizer_updates_per_rollout_batch=1,
                      sample_ids_sha256=digest(sorted(r["sample_id"] for r in rows)), verifier=verifier,
                      direct=dict(metrics=metrics, influence=expected, status="PASS"))
        write(folder / f"update_{step}.json", record)
    receipts.verify_trace(folder, dict(req, limit=last), sync_end=last-1)
    assert checked == list(range(first + 1, last + 1))
    for key, value in [("step", 56), ("scale_baseline", 0), ("optimizer_steps", 2)]:
        record["direct"]["metrics"] = dict(metrics, **{key:value})
        write(folder / f"update_{last}.json", record)
        with pytest.raises(RuntimeError, match="serial"):
            receipts.check_update(folder, req, last, expected)


@pytest.mark.parametrize("change", [dict(nodes=3), dict(fast_validation=False), dict(queue="spot"),
                                    dict(dual_recovery=True), dict(dual_training=1), dict(tau=0),
                                    dict(start=54), dict(start=50), dict(stage="recovery")])
def test_wrong_two_node_training_rejected(tmp_path, change):
    with pytest.raises(RuntimeError, match="two-node training request"):
        receipts.verify_trace(tmp_path, dict(request(tmp_path), **change))


@pytest.mark.parametrize("arm", ["a", "b"])
def test_restore_200_requires_canonical_final_validation(tmp_path, monkeypatch, arm):
    req = dict(request(tmp_path, arm), start=200)
    folder, root = Path(req["folder"]), Path(req["root"])
    monkeypatch.setattr(receipts, "latest", lambda *a: 200)
    monkeypatch.setattr(receipts, "boundary", lambda *a: {"sampler": {"sha256":"s"}})
    monkeypatch.setattr(scale_topology, "verify_trace", lambda *a, **kw: None)
    common = dict(identity="run", step=200)
    write(folder / "resume.json", dict(**common, checkpoint=str(root / "checkpoints/global_step_200"),
                                       model_optimizer_scheduler_rng_and_loader=True))
    write(folder / "curriculum_resume.json", dict(**common, ratios=dict.fromkeys(DOMAINS, .25)))
    write(folder / "driver_done.json",dict(**common, start=200, sampler="s"))
    write(folder / "result.json",dict(**common,status="PASS", start=200,
          physical_gpu_memory=dict(nodes=[dict(devices=list(range(8)))]*2)))
    for step in range(0, 201, 10):
        write(root / f"validation/step_{step}.json", dict(step=step, identity="run", status="PASS",
              arm="direct_" + arm, metrics={SELECTION_KEY:.6}))
    receipts.verify_pass(req)
    write(root / "validation/step_200.json", dict(step=200, identity="run", status="FAIL", arm="direct_" + arm))
    with pytest.raises(RuntimeError, match="official validation"):
        receipts.verify_pass(req)
