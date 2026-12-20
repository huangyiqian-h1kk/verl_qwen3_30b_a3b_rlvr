"""Exercise a synced Reserved save, deferred validation, and SPOT restart on CPU."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS

import pytest
from d4_teachers.common import file_sha, now, read, write
from direct_verl import plan, receipts, runtime, scale_topology as top
from direct_verl.three_binding import PREFIX
from test_flex_runtime import PROBS, manifest, request, save, segment
from test_three_topology import Error, trace


def source(tmp_path, arm="a"):
    root = tmp_path.resolve() / (PREFIX + "e"*40) / arm
    req = dict(request(root, 3, 8, 200, "reserved"), queue="reserved", schema=plan.THREE_SCHEMA,
               revision="e"*40, probe_result_sha="calibrated")
    folder = Path(req["folder"])
    write(folder / "request.json", req)
    write(folder / "handoff.json", dict(identity="run", attempt=folder.name, from_nodes=3,
          to_nodes=3, from_queue="reserved", to_queue="spot"))
    return req, root, folder


@pytest.mark.parametrize("arm", ["a", "b"])
def test_handoff_must_be_current_fresh_verified_save(tmp_path, arm):
    req, root, folder = source(tmp_path, arm)
    save(req, 15)
    assert receipts.handoff_ready(req, 15)
    for step in (8, 9, 16, 200):
        assert not receipts.handoff_ready(req, step)
    for change in (dict(queue="spot"), dict(stage="qualify8"), dict(start=15)):
        assert not receipts.handoff_ready(dict(req, **change), 15)
    with pytest.raises(RuntimeError, match="Foreign handoff"):
        receipts.handoff_ready(dict(req, start=10), 15)
    path = folder / "handoff.json"
    marker = read(path)
    for change in (dict(to_nodes=2), dict(to_queue="reserved"), dict(attempt="foreign")):
        write(path, dict(marker, **change))
        assert not receipts.handoff_ready(req, 15)
    write(path, marker)
    (root / "checkpoints/global_step_15/actor/state").write_bytes(b"changed")
    with pytest.raises(RuntimeError, match="Committed checkpoint changed"):
        receipts.handoff_ready(req, 15)


def test_weight_publication_yields_only_to_live_bound_spot(tmp_path, monkeypatch):
    from direct_verl import scale_reward, trainer
    req, root, folder = source(tmp_path)
    monkeypatch.setenv("D4_MOPD_ATTEMPT", folder.name)
    monkeypatch.setattr(trainer.MOPDTrainer, "init_workers", lambda obj: None)
    monkeypatch.setattr(scale_reward, "init_replica", lambda obj: None)
    obj = trainer.Trainer.__new__(trainer.Trainer)
    with top.install():
        obj.config = plan.compose(manifest(root), req)

    class Loader:
        sampler = NS(identity="draw")
        num_workers = 0

        def __len__(self):
            return 200

    obj.train_dataloader, obj.total_training_steps = Loader(), 200
    synced = []
    obj.checkpoint_manager = NS(update_weights=synced.append, replicas=list(range(6)))
    obj.init_workers()
    save(req, 10)
    for step in (8, 9, 10):
        obj.global_steps = step
        obj.checkpoint_manager.update_weights(step)
    target = folder.parent / "spot"
    slot = dict(root=str(root), identity="run", arm=req["arm"], queue="spot", nodes=3, folder=str(target))
    write(target / "submitted.json", dict(id="123.pbs1"))
    for change in (dict(queue="reserved"), dict(identity="other"), dict(nodes=2), {}):
        write(target / "slot.json", dict(slot, **change))
        ready = dict(id="123.pbs1", slot_sha=file_sha(target / "slot.json"), utc=now())
        write(folder / "successor.json", dict(ready, folder=str(target)))
        write(target / "standby.json", ready)
        if change:
            obj.checkpoint_manager.update_weights(10)
    with pytest.raises(trainer.Handoff):
        obj.checkpoint_manager.update_weights(10)
    assert synced == [8, 9, 10, 10, 10, 10, 10]
    assert read(folder / "sync_10.json")["replicas"] == 6
    write(target / "revoked.json", {})
    obj.checkpoint_manager.update_weights(10)


def test_defer_only_final_validation_until_spot_restore(tmp_path, monkeypatch):
    req, root, folder = source(tmp_path)
    save(request(root, 3, 4, 8, "qualification"), 8)
    segment(req, 10)
    for name in ("result", "driver_done"):
        path = folder / (name + ".json")
        write(path, dict(read(path), handoff_to_nodes=3, handoff_to_queue="spot"))
    # Exercise the real scale trace with all six replicas, isolating verifier metrics.
    monkeypatch.setattr(receipts, "check_update", lambda *args: PROBS)
    rows = trace(folder, 8, 10)
    for path in [*folder.glob("sync_*.json"), *folder.glob("update_*.json")]:
        write(path, dict(read(path), identity="run"))
    def record(items):
        (folder / "phase_events.jsonl").write_text("".join(json.dumps(e)+"\n" for e in items))
    record(rows)
    with pytest.raises(Error, match="Unexpected evaluation"):
        receipts.verify_pass(req)
    record([e for e in rows if not e.get("validation")])
    receipts.verify_pass(req)
    with pytest.raises(Error, match="Missing validation"):
        receipts.verify_trace(folder, dict(req, limit=10))
    for name in ("result", "driver_done"):
        path = folder / (name + ".json")
        original = read(path)
        write(path, dict(original, handoff_to_queue="reserved"))
        with pytest.raises(RuntimeError, match="Unverified training handoff"):
            receipts.verify_pass(req)
        write(path, original)
    (folder / "sync_10.json").unlink()
    with pytest.raises(FileNotFoundError):
        receipts.verify_pass(req)


@pytest.mark.parametrize("cached", [True, False])
def test_after_handoff_validate_before_first_draw(tmp_path, cached):
    folder = tmp_path.resolve() / "attempts" / "spot"
    rows = trace(folder, 10, 11, cached=cached)
    path = folder / "phase_events.jsonl"
    path.write_text("".join(json.dumps(e)+"\n" for e in rows))
    top.verify_trace(folder, "di", 10, 11, nodes=3, training=True)
    if cached:
        (tmp_path / "validation/step_10.json").unlink()
    else:
        path.write_text("".join(json.dumps(e)+"\n" for e in rows if not e.get("validation")))
    with pytest.raises(Error, match="Missing validation"):
        top.verify_trace(folder, "di", 10, 11, nodes=3, training=True)


@pytest.mark.parametrize("queue", ["spot", "reserved"])
def test_runtime_allows_both_queues_only_for_race(tmp_path, monkeypatch, queue):
    req, root, folder = source(tmp_path)
    req["queue"] = queue
    path = folder / "request.json"
    write(path, req)
    write(root / "plan.json", dict(identity="run"))
    write(folder / "owner.json", dict(id="123.pbs1", request_sha=file_sha(path)))
    monkeypatch.setenv("PBS_JOBID", "123.pbs1")
    monkeypatch.setenv("D4_MOPD_ATTEMPT", folder.name)
    monkeypatch.setattr(sys, "argv", ["runtime", "execute", "--request", str(path)])
    monkeypatch.setattr(runtime, "verify_plan", lambda *args: None)
    launches = []
    monkeypatch.setattr(runtime, "execute", launches.append)
    runtime.main()
    assert launches == [req]
    with pytest.raises(RuntimeError):
        plan.request_nodes(dict(req, root=str(tmp_path / "direct_three_spot_original" / "a"), queue="reserved"))


@pytest.mark.parametrize("cached", [False, True])
def test_native_spot_restart_restores_sampler_and_evaluates_once(tmp_path, monkeypatch, cached):
    from direct_verl.trainer import Trainer, RayPPOTrainer
    from d4_mopd import checkpoints
    from d4_mopd.metrics import SELECTION_KEY

    req, root, _ = source(tmp_path)
    saved = save(req, 10)
    folder = root / "attempts" / "spot"
    resumed = dict(req, queue="spot", start=10, folder=str(folder))
    with top.install():
        cfg = plan.compose(manifest(root), resumed)
    canonical = root / "validation/step_10.json"
    scores = {SELECTION_KEY: .5}
    if cached:
        ref = checkpoints.evaluation_reference(root / "checkpoints", "run", "direct_a", 10, "draw")
        write(canonical, dict(status="PASS", step=10, identity="run", arm="direct_a", split="validation",
                              test_used_for_selection=False, metrics=scores, **ref))
    restored, evaluated = [], []
    monkeypatch.setenv("D4_MOPD_ATTEMPT", folder.name)
    monkeypatch.setattr(RayPPOTrainer, "_load_checkpoint", lambda self: setattr(self, "global_steps", 10))
    monkeypatch.setattr(RayPPOTrainer, "_validate", lambda self: evaluated.append(self.global_steps) or scores)
    obj = Trainer.__new__(Trainer)
    obj.config, obj.folder = cfg, folder
    obj.phase_runtime = NS(assert_training_ready=lambda: None)
    obj.sampler = NS(identity="draw", cursor=20480, ratios=PROBS,
                     state_dict=lambda: saved, load_state_dict=restored.append)
    obj.train_dataloader = NS(sampler=obj.sampler)
    obj._load_checkpoint()
    assert restored == [saved] and cfg.trainer.val_before_train
    assert cfg.trainer.resume_from_path == str(root / "checkpoints/global_step_10")
    assert obj._validate() == scores and read(canonical)["step"] == 10
    assert evaluated == ([] if cached else [10])
