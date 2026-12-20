"""One-host Direct probe follows the native single-node phase contract."""
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from d4_mopd import DOMAINS, phase_runtime
from d4_mopd.spec import load_spec
from d4_teachers.common import digest, read, write
from direct_verl import plan, receipts

VERL = Path(os.environ.get("D4_MOPD_VERL_SRC", Path(__file__).resolve().parents[3] / "upstream_verl"))
sys.path.append(str(VERL))


def request_for(root):
    return dict(start=0, limit=2, root=str(root), folder=str(root / "attempts" / "example"),
                identity="single-id", upstream="reference", sampler_identity="sampler",
                arm="single_probe", tau=None)


def test_single_config_and_unchanged_actor(tmp_path):
    from d4_mopd.preflight import validate_native_config
    from verl.checkpoint_engine import CheckpointEngineRegistry
    from omegaconf import OmegaConf

    assert CheckpointEngineRegistry.get("naive") is not None
    assert "PhasedCheckpointEngineManager" in phase_runtime._load_adapters()
    m = dict(spec=load_spec(), verl_src=str(VERL), max_prompt_tokens=4096, student={"path": "model"},
             data={s: [str(tmp_path / (s + ".parquet"))] for s in ("train", "validation", "test")},
             teachers={d: {"path": d} for d in DOMAINS}, identity="base", manifest_path=str(tmp_path / "m"))
    req = request_for(tmp_path / "single_probe")
    c = plan.compose(m, req)
    joint = plan.compose(m, dict(req, arm="probe"))
    assert c.mopd.execution_profile == "single_node" and c.mopd.identity == "single-id"
    assert c.trainer.experiment_name == "direct_single_probe"
    assert c.mopd.arm == "direct_probe" and c.mopd.direct_arm == "probe"
    assert not c.trainer.val_before_train and c.trainer.save_freq == c.trainer.test_freq == -1
    assert c.actor_rollout_ref.rollout.checkpoint_engine.backend == "naive"
    assert c.data.train_batch_size == 2048 and c.actor_rollout_ref.rollout.max_model_len == 65536
    assert OmegaConf.to_container(c.actor_rollout_ref.actor) == OmegaConf.to_container(joint.actor_rollout_ref.actor)
    assert validate_native_config(c)["teacher_gpus"] == 8
    assert plan.roots(tmp_path, "single_probe") == {"single_probe_root": req["root"]}
    assert "single_probe_root" not in plan.roots(tmp_path)
    assert plan.schema("single_probe") != plan.schema("probe")
    assert plan.binding(tmp_path / "single_probe", "single_probe") == dict(tau=None, probe_result_sha=None)
    for bad in (dict(start=1), dict(limit=8), dict(tau=1.e-7)):
        with pytest.raises(RuntimeError, match="start from base"):
            plan.compose(m, dict(req, **bad))
    for changed in (dict(max_num_seqs=8), dict(max_num_batched_tokens=4096), dict(max_context_tokens=32768),
                    dict(train_batch_size=1024), dict(actor_tp=4), dict(teacher_tp=4)):
        with pytest.raises(RuntimeError, match="Changed single-node"):
            plan.compose(dict(m, spec=dict(m["spec"], **changed)), req)


def test_single_reads_both_live_replica_versions(monkeypatch):
    from direct_verl import trainer

    def replica(index, version):
        server = SimpleNamespace(replica_rank=index, global_steps=version)
        handle = SimpleNamespace(__ray_call__=SimpleNamespace(remote=lambda fn: fn(server)))
        return SimpleNamespace(server_handle=handle, rollout_mode=SimpleNamespace(name="HYBRID"),
                               world_size=4, replica_rank=index)

    manager = SimpleNamespace(backend="naive", student_asleep=False, replicas=[replica(0, 1), replica(1, 1)])
    monkeypatch.setattr(trainer.ray, "get", lambda calls, timeout: calls)
    assert trainer._single_versions(manager, 1) == [(0, 1), (1, 1)]
    manager.replicas[1] = replica(1, 0)
    with pytest.raises(RuntimeError, match="Stale"):
        trainer._single_versions(manager, 1)


def single_trace(req):
    folder, identity = Path(req["folder"]), req["identity"]
    events = [dict(stage=stage, event="FINISH", teacher=d) for d in DOMAINS
              for stage in ("teacher_init", "teacher_initial_sleep")]
    for step in range(3):
        if step:
            for stage in ("student_generation", "student_sleep", "teachers_wake", "teacher_scoring",
                          "teachers_sleep", "training_verifier", "student_update"):
                events.append(dict(stage=stage, event="FINISH", step=step if stage in
                                   ("training_verifier", "student_update") else None))
            counts = dict(zip(DOMAINS, (512,) * 4 if step == 1 else (939, 475, 369, 265)))
            rows = [dict(uid=str(i), sample_id=str(i), step=step, domain=d) for i, d in enumerate(
                d for d in DOMAINS for _ in range(counts[d]))]
            probs = dict.fromkeys(DOMAINS, .25)
            summary = dict(step=step, records_sha256=digest(rows), status="PASS", domain_means=probs, rows=2048)
            write(folder / f"influence_verifier/step_{step}/scores.json", dict(records=rows, summary=summary))
            write(folder / f"update_{step}.json", dict(
                step=step, identity=identity, optimizer_updates_per_rollout_batch=1, verifier=summary,
                sample_ids_sha256=digest(sorted(r["sample_id"] for r in rows)),
                curriculum=dict(step=step, diagnostic=dict(probe_fixed=True), counts=counts, ratios=probs,
                                next_ratios=probs, influence=probs, kl=probs),
                direct=dict(status="PRIMED" if step == 1 else "PASS", influence=None if step == 1 else probs,
                            probe_tau=None if step == 1 else 1.e-7)))
        events.append(dict(stage="student_weight_sync", event="FINISH", step=step))
        write(folder / f"sync_{step}.json", dict(status="PASS", step=step, identity=identity,
                                                 replicas=2, versions=[[0, step], [1, step]]))
    trace = folder / "phase_events.jsonl"
    trace.write_text("".join(json.dumps(e) + "\n" for e in events))
    write(folder / "driver_done.json", dict(identity=identity, step=2, start=0))
    write(folder / "resume.json", dict(identity=identity, step=0, model_optimizer_scheduler_rng_and_loader=False))
    write(folder / "curriculum_resume.json", dict(identity=identity, step=0))
    write(folder / "result.json", dict(status="PASS", identity=identity, step=2, tau=1.e-7,
                                       physical_gpu_memory={"nodes": [{"devices": list(range(8))}]}))
    return folder


def test_single_cannot_qualify_joint_or_publish_checkpoints(tmp_path):
    req = request_for(tmp_path / "single_probe")
    folder = single_trace(req)
    receipts.verify_pass(req)
    with pytest.raises(RuntimeError, match="telemetry"):
        receipts.verify_pass(dict(req, arm="probe"))
    result = read(folder / "result.json")
    result["physical_gpu_memory"]["nodes"] *= 2
    write(folder / "result.json", result)
    with pytest.raises(RuntimeError, match="placement"):
        receipts.verify_pass(dict(req, arm="probe"))
    (tmp_path / "single_probe/checkpoints/global_step_2").mkdir(parents=True)
    with pytest.raises(RuntimeError, match="Diagnostic produced"):
        receipts.latest(req["root"], req)


def test_single_requires_ordered_phases_and_fresh_sync(tmp_path):
    req = request_for(tmp_path / "single_probe")
    folder = single_trace(req)
    sync = folder / "sync_1.json"
    good = read(sync)
    write(sync, dict(good, versions=[[0, 1], [1, 0]]))
    with pytest.raises(RuntimeError, match="stale"):
        receipts.verify_pass(req)
    write(sync, good)
    trace = folder / "phase_events.jsonl"
    trace.write_text(trace.read_text().replace('"teachers_sleep"', '"teachers_wake"', 1))
    with pytest.raises(RuntimeError, match="out-of-order"):
        receipts.verify_pass(req)
