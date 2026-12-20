"""One Direct lineage across single-node and joint-rollout allocations."""
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import random
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from d3_mopd.curriculum import digest as sampler_digest
from d4_mopd import DOMAINS, checkpoints
from d4_mopd.metrics import SELECTION_KEY
from d4_mopd.spec import load_spec
from d4_teachers.common import digest, read, write
from direct_verl import plan, receipts

VERL = Path(os.environ.get("D4_MOPD_VERL_SRC", Path(__file__).resolve().parents[3] / "upstream_verl"))
sys.path.append(str(VERL))
PROBS = dict.fromkeys(DOMAINS, .25)


def manifest(root):
    return dict(spec=load_spec(), verl_src=str(VERL), max_prompt_tokens=4096, student={"path": "model"},
                data={s: [str(root / (s + ".parquet"))] for s in ("train", "validation", "test")},
                teachers={d: {"path": d} for d in DOMAINS}, identity="base", manifest_path=str(root / "m"))


def request(root, nodes, start, limit, attempt):
    return dict(root=str(root), arm=root.name, identity="run", nodes=nodes,
                stage="train" if limit == 200 else f"qualify{limit}", start=start, limit=limit,
                folder=str(root / "attempts" / attempt), tau=1.e-7, upstream="reference", sampler_identity="draw")


@pytest.mark.parametrize("arm", ["a", "b"])
def test_both_layouts_validate_same_full_actor(tmp_path, arm):
    from omegaconf import OmegaConf
    root = tmp_path / arm
    root.mkdir()
    req = request(root, 1, 0, 4, "test")
    assert plan.roots(tmp_path, arm) == {k + "_root": str(tmp_path / k)
                                        for k in ("probe", "single_probe", "a", "b")}
    configs = plan.validate_configs(manifest(root), req, root)
    for key in configs:
        cfg = OmegaConf.load(root / f"cpu_config_{key}.yaml")
        nodes, limit = key.split("n_")
        assert cfg.mopd.arm == "direct_" + arm and cfg.mopd.direct_arm == arm
        assert cfg.mopd.direct_tau == (req["tau"] if arm == "a" else 0)
        assert cfg.mopd.identity == "run" and cfg.mopd.sampler_identity == "draw"
        assert cfg.trainer.default_local_dir == str(root / "checkpoints")
        assert cfg.trainer.test_freq == 10 and cfg.trainer.val_before_train
        assert cfg.trainer.save_freq == (5 if limit == "200" else 4)
        assert cfg.trainer.total_training_steps == 200
        assert cfg.actor_rollout_ref.rollout.checkpoint_engine.backend == ("naive" if nodes == "1" else "nccl")
    configs["1n_8"]["recipe"] = "changed"
    with pytest.raises(RuntimeError, match="diverged"):
        plan.validate_layouts(configs)


@pytest.mark.parametrize("arm,nodes", [("a", True), ("b", 1.0), ("b", 3), ("probe", 1), ("single_probe", 2)])
def test_invalid_layout_is_rejected(arm, nodes):
    with pytest.raises(RuntimeError, match="node count"):
        plan.request_nodes(dict(arm=arm, nodes=nodes, stage="train"))


def save(req, end):
    import torch
    folder = Path(req["root"]) / f"checkpoints/global_step_{end}"
    write(folder / "actor/ckpt_contents.json", dict(framework="megatron", global_step=end, world_size=8,
          contents={k: dict(path="state") for k in ("model", "optimizer", "lr_scheduler", "rng_state")}))
    (folder / "actor/state").write_bytes(b"state")
    (folder / "data.pt").write_bytes(b"data")
    torch.save(dict(random=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state()),
               folder / "driver.pt")
    state = dict(identity="draw", cursor=end * 2048, ratios=PROBS, history=[dict(influence=PROBS)] * end)
    snapshot = dict(identity="draw", cursor=end * 2048, sha256=sampler_digest(state), state_json=json.dumps(state))
    write(folder / "direct.json", dict(identity="run", sampler=snapshot, loaded_step=req["start"], step=end,
                                       source_attempt=Path(req["folder"]).name))
    checkpoints.commit(folder, "run", "direct_" + req["arm"], end, "draw", resumed_from=req["start"])
    return snapshot


def update(req, step):
    folder = Path(req["folder"])
    rows = [dict(sample_id=str(i), uid=str(i), domain=DOMAINS[i // 512], step=step) for i in range(2048)]
    summary = dict(status="PASS", step=step, rows=2048, records_sha256=digest(rows), domain_means=PROBS)
    write(folder / f"influence_verifier/step_{step}/scores.json", dict(records=rows, summary=summary))
    a = req["arm"] == "a"
    obs = dict(step=step, counts=dict.fromkeys(DOMAINS, 512), ordered_ids="ids", kl=PROBS, influence=PROBS,
               diagnostic=dict(tau=req["tau"] if a else 0, updated=a), ratios=PROBS,
               jittered_ratios=PROBS, next_ratios=PROBS)
    write(folder / f"update_{step}.json", dict(step=step, identity="run", optimizer_updates_per_rollout_batch=1,
          curriculum=obs, sample_ids_sha256=digest(sorted(r["sample_id"] for r in rows)),
          direct=dict(status="PASS", influence=PROBS), verifier=summary))


def segment(req, end, *, handoff=False):
    root, folder, start = Path(req["root"]), Path(req["folder"]), req["start"]
    one = req["nodes"] == 1
    write(folder / "request.json", req)
    write(root / "cpu_preflight.json", dict(replay=dict(ordered_draws=["ids"] * 20)))
    write(root / "validation/step_0.json", dict(status="PASS", identity="run", step=0,
          arm="direct_" + req["arm"], metrics={SELECTION_KEY: .5}))
    snap = receipts.boundary(root, req, start)["sampler"] if start else {}
    write(folder / "resume.json", dict(identity="run", step=start, model_optimizer_scheduler_rng_and_loader=bool(start)))
    write(folder / "curriculum_resume.json", dict(identity="run", step=start, ratios=PROBS, sampler=snap.get("sha256")))
    events = ([dict(stage=stage, event="FINISH", teacher=d) for d in DOMAINS
               for stage in ("teacher_init", "teacher_initial_sleep")] if one else
              [dict(stage="joint_placement", event="VERIFIED")])
    for step in range(start, end + 1):
        if step > start:
            update(req, step)
            if one:
                events.extend(dict(stage=s, event="FINISH") for s in ("student_generation", "student_sleep",
                              "teachers_wake", "teacher_scoring", "teachers_sleep"))
                events.extend(dict(stage=s, event="FINISH", step=step) for s in ("training_verifier", "student_update"))
            else:
                events.append(dict(stage="joint_dispatch", event="VERIFIED", validation=False, step=step,
                                   weight_step=step-1, prompts_by_replica=[512] * 4))
        versions = [[i, step] for i in range(2 * req["nodes"])]
        events.append(dict(stage="student_weight_sync", event="FINISH", step=step) if one else
                      dict(stage="joint_versions", event="VERIFIED", step=step, versions=versions))
        if one and step == 0:
            events.append(dict(stage="validation_generation", event="FINISH"))
        write(folder / f"sync_{step}.json", dict(identity="run", status="PASS", step=step, replicas=len(versions),
                                                 versions=versions))
    (folder / "phase_events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    saved = save(req, end) if start < end else snap
    extra = {"handoff_to_nodes": 2} if handoff else {}
    if handoff:
        write(folder / "handoff.json", dict(identity="run", attempt=folder.name, from_nodes=1, to_nodes=2))
    write(folder / "driver_done.json", dict(identity="run", step=end, start=start, sampler=saved["sha256"], **extra))
    write(folder / "result.json", dict(status="PASS", identity="run", step=end, start=start, **extra,
          physical_gpu_memory=dict(nodes=[dict(devices=list(range(8)))] * req["nodes"])))


@pytest.mark.parametrize("arm,first,second", [("a", 1, 2), ("b", 2, 1), ("a", 1, 1)])
def test_qualification_and_resume_share_lineage(tmp_path, arm, first, second):
    root = tmp_path / arm
    for start, end, nodes in ((0, 4, first), (4, 8, second)):
        req = request(root, nodes, start, end, str(end))
        segment(req, end)
        receipts.verify_pass(req)
        assert receipts.latest(root, dict(req, nodes=3-nodes)) == end
        assert not receipts.handoff_ready(req, end)
    # A lost final sync may be completed by a fresh allocation on the other layout.
    (Path(req["folder"]) / "sync_8.json").unlink()
    retry = request(root, 3-second, 8, 8, "retry")
    segment(retry, 8)
    receipts.verify_pass(retry)
    (Path(req["folder"]) / "sync_7.json").unlink()
    with pytest.raises(FileNotFoundError):
        receipts.verify_pass(retry)


def test_handoff_only_after_new_complete_checkpoint(tmp_path):
    root = tmp_path / "a"
    req = request(root, 1, 8, 200, "source")
    save(request(root, 2, 4, 8, "prior"), 8)
    segment(req, 10, handoff=True)
    assert not (root / "validation/step_10.json").exists()
    receipts.verify_pass(req)
    assert receipts.handoff_ready(req, 10)
    for invalid in (8, 9, 200):
        assert not receipts.handoff_ready(req, invalid)
    assert not receipts.handoff_ready(dict(req, nodes=2), 10)
    signal = Path(req["folder"]) / "handoff.json"
    write(signal, dict(read(signal), attempt="foreign"))
    with pytest.raises(RuntimeError, match="Unverified"):
        receipts.verify_pass(req)


def test_trainer_releases_only_after_sync_and_full_save(tmp_path, monkeypatch):
    from direct_verl import trainer

    class Loader:
        sampler = SimpleNamespace(identity="draw")
        num_workers = 0

        def __len__(self):
            return 200

    root = tmp_path / "a"
    req = request(root, 1, 8, 200, "running")
    folder = Path(req["folder"])
    write(folder / "request.json", req)
    write(folder / "handoff.json", dict(identity="run", attempt=folder.name, from_nodes=1, to_nodes=2))
    monkeypatch.setenv("D4_MOPD_ATTEMPT", folder.name)
    monkeypatch.setattr(trainer.MOPDTrainer, "init_workers", lambda self: None)
    monkeypatch.setattr(trainer, "_single_versions", lambda manager, step: [[0, step], [1, step]])
    obj = trainer.Trainer.__new__(trainer.Trainer)
    obj.config = plan.compose(manifest(root), req)
    obj.train_dataloader, obj.total_training_steps = Loader(), 200
    synced = []
    obj.checkpoint_manager = SimpleNamespace(update_weights=synced.append, replicas=[0, 1])
    obj.init_workers()
    for step in (8, 9):
        obj.global_steps = step
        obj.checkpoint_manager.update_weights(step)
    obj.global_steps = 10
    save(req, 10)
    # A handoff marker alone cannot interrupt training.
    obj.checkpoint_manager.update_weights(10)
    target = folder.parent / "standby"
    ready = dict(id="123.pbs1", slot_sha="q", utc=datetime.now(timezone.utc).isoformat())
    write(folder / "successor.json", dict(ready, folder=str(target)))
    write(target / "standby.json", ready)
    obj.global_steps = 15
    save(req, 15)
    with pytest.raises(trainer.Handoff):
        obj.checkpoint_manager.update_weights(15)
    assert synced == [8, 9, 10, 15] and read(folder / "sync_15.json")["versions"] == [[0, 15], [1, 15]]


def test_stale_withdrawn_or_wrong_standby_cannot_trigger_handoff(tmp_path):
    from direct_verl.trainer import _live_successor
    src, dst = tmp_path / "attempts/single", tmp_path / "attempts/dual"
    now = datetime.now(timezone.utc)
    heartbeat = dict(id="123.pbs1", slot_sha="q", utc=now.isoformat())
    proof = dict(heartbeat, folder=str(dst))
    write(src / "successor.json", proof)
    assert not _live_successor(src)
    write(dst / "standby.json", heartbeat)
    assert _live_successor(src)
    for change in (dict(id="124.pbs1"), dict(slot_sha="other"), dict(utc="invalid"),
                   dict(utc=(now-timedelta(seconds=101)).isoformat())):
        write(dst / "standby.json", dict(heartbeat, **change))
        assert not _live_successor(src)
    write(dst / "standby.json", heartbeat)
    for change in (dict(utc=(now-timedelta(seconds=181)).isoformat()),
                   dict(folder=str(src)), dict(folder=str(tmp_path / "other"))):
        write(src / "successor.json", dict(proof, **change))
        assert not _live_successor(src)
    write(src / "successor.json", proof)
    for filename in ("revoked.json", "standby_exit.json"):
        write(dst / filename, {})
        assert not _live_successor(src)
        (dst / filename).unlink()


@pytest.mark.parametrize("nodes,step", [(2, 10), (1, 15), (1, 20), (2, 200)])
def test_native_restart_validates_only_due_steps(tmp_path, monkeypatch, nodes, step):
    from direct_verl.trainer import Trainer, RayPPOTrainer
    root = tmp_path / "a"
    saved = save(request(root, 3-nodes, 8, 200, "source"), step)
    req = request(root, nodes, step, 200, "resume")
    c = plan.compose(manifest(root), req)
    monkeypatch.setenv("D4_MOPD_ATTEMPT", "resume")
    monkeypatch.setattr(RayPPOTrainer, "_load_checkpoint", lambda self: setattr(self, "global_steps", step))
    obj = Trainer.__new__(Trainer)
    obj.config, obj.folder = c, Path(req["folder"])
    obj.phase_runtime = SimpleNamespace(assert_training_ready=lambda: None)
    restored = []
    obj.sampler = SimpleNamespace(identity="draw", cursor=step * 2048, ratios=PROBS,
                                  state_dict=lambda: saved, load_state_dict=restored.append)
    obj.train_dataloader = SimpleNamespace(sampler=obj.sampler)
    obj._load_checkpoint()
    assert restored == [saved]
    assert c.trainer.resume_from_path == str(root / f"checkpoints/global_step_{step}")
    assert c.trainer.val_before_train == (step % 10 == 0)
    assert c.trainer.val_only == (step == 200)
