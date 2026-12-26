"""Exercise the cost profiles on CPU against the pinned verl interfaces."""
import asyncio
from copy import deepcopy
import os
from pathlib import Path
import sys

import pytest

from d4_mopd import DOMAINS, phase_runtime as phase
from d4_mopd.spec import load_spec
from d4_teachers.common import digest, read, write
from direct_verl import cost_runtime as run, cost_topology as top, scale_topology
from direct_verl.scale_rollout import SlotRouter, WINDOW

VERL = Path(os.environ.get("D4_MOPD_VERL_SRC", Path(__file__).resolve().parents[3] / "upstream_verl"))
sys.path.append(str(VERL))


def inputs(root, case, method):
    manifest = dict(spec=load_spec(), verl_src=str(VERL), max_prompt_tokens=4096,
                    data={s: [str(root / (s + ".parquet"))] for s in ("train", "validation", "test")},
                    student={"path": "student"}, teachers={d: {"path": d} for d in DOMAINS},
                    manifest_path=str(root.parent / "manifest.json"), identity="original")
    req = dict(cost_case=case, cost_method=method, nodes=1 if case == "single" else 2,
               start=170, limit=174 if case in ("single", "dual") else 180, root=str(root),
               folder=str(root / "attempts" / "immutable"), cost_history=str(root / "kl.csv"),
               cost_checkpoint=str(root.parent / "frozen" / "global_step_170"),
               identity="test", upstream="ref", sampler_identity="sampler", queue="spot", fast_validation=True)
    return manifest, req


@pytest.mark.parametrize("case,method", [(k, method) for k, methods in top.METHODS.items() for method in methods])
def test_native_factory(tmp_path, case, method):
    from d4_mopd.preflight import validate_native_config
    from omegaconf import OmegaConf
    from verl.trainer.ppo.utils import Role
    from verl.utils.import_utils import load_class_from_fqn

    m, req = inputs(tmp_path, case, method)
    cfg = run.compose(m, req)
    assert top.mode(cfg) == method
    with top.install(cfg):
        assert validate_native_config(cfg)["teacher_gpus"] == 8
        rpm = phase.shared_resource_pool_manager(cfg, {Role.ActorRollout: "", Role.TeacherModel: ""})
        assert rpm.get_n_gpus() == 8 * req["nodes"]
        assert rpm.max_colocate_count >= 3
        with phase.teacher_initialization_hook(cfg):
            agent = load_class_from_fqn(cfg.actor_rollout_ref.rollout.agent.agent_loop_manager_class)
            assert issubclass(agent, phase.PhasedAgentLoopManager)
            if case != "single":
                assert scale_topology.validate_config(cfg) == 2 and agent is scale_topology.ScaleAgentLoopManager
                assert scale_topology._resume_means(cfg.mopd) == {}
    for key, value in (("mopd.segment_start", 0), ("mopd.optimized_dual", True),
                       ("trainer.val_before_train", True), ("trainer.save_freq", 1),
                       ("trainer.del_local_ckpt_after_load", True), ("actor_rollout_ref.rollout.n", 4),
                       ("actor_rollout_ref.rollout.max_num_seqs", 8),
                       ("actor_rollout_ref.rollout.max_model_len", 8192), ("data.train_batch_size", 512)):
        changed = deepcopy(cfg)
        OmegaConf.update(changed, key, value)
        with pytest.raises(RuntimeError):
            top.install(changed)


@pytest.mark.parametrize("change", [dict(nodes=1), dict(start=169), dict(limit=180), dict(cost_method="native"),
                                     dict(queue="reserved"), dict(dual_training=True)])
def test_reject_misbound_layout(tmp_path, change):
    m, req = inputs(tmp_path, "dual", "dual_probe")
    with pytest.raises(RuntimeError):
        run.compose(m, dict(req, **change))


def test_cost_router_cold_then_measured_no_validation():
    async def draw(router, step):
        router.begin(step, step-1, list(DOMAINS)*512)
        calls = [asyncio.create_task(router.acquire(str(i), i, 32, 65504)) for i in range(2048)]
        await asyncio.sleep(0)
        assert len(router.running) == WINDOW * 4
        for i in range(2048):
            rank, _ = await calls[i]
            router.complete(str(i), rank, 42, step-1)
        rows, info = router.finish(step)
        assert len(rows) == 2048 and sum(info["prompts_by_replica"]) == 2048
        assert info["prior_mean_response"] == ({} if step == 171 else dict.fromkeys(DOMAINS, 42))

    for kwargs in (dict(cost_limit=167), dict(cost_limit=174, dual_training=True),
                   dict(cost_limit=174, means=dict.fromkeys(DOMAINS, 5)), {}):
        with pytest.raises(RuntimeError):
            SlotRouter(range(4), start=170, **kwargs)
    router = SlotRouter(range(4), start=170, cost_limit=174)
    with pytest.raises(RuntimeError):
        router.begin(170, 170, list(DOMAINS)*2, validation=True)
    for step in range(171, 175):
        asyncio.run(draw(router, step))
    with pytest.raises(RuntimeError):
        router.begin(175, 174, list(DOMAINS)*512)


def teacher_proof(folder, step):
    domains = [d for d in DOMAINS for _ in range(512)]
    rows = [str(i) for i in range(2048)]
    calls = [dict(worker=i%8, rows=list(range(i, i+32)), tokens=128, width=4, domain=domains[i],
                  start_ns=40+i, end_ns=140+i) for i in range(0, 2048, 32)]
    proof = dict(rows=2048, source_uids=rows, domains=domains, calls=calls, status="PASS", step=step,
                 identity="test", source_uid_sha256=digest(rows), teacher_workers=8,
                 verifier_workers=0, rpc_cap=16, full_width=4, transported_positions=8192,
                 teacher_seconds=(calls[-1]["end_ns"]-40)/1e9)
    write(folder / f"scoring_step_{step}.json", proof)
    return proof


def test_receipt_without_cpu_verifier(tmp_path):
    step = 171
    proof = teacher_proof(tmp_path, step)
    rows = list(reversed(proof["source_uids"]))
    clock = dict(start_ns=1, end_ns=110, actor_start_ns=10, actor_end_ns=100)
    result = top.forward_receipt(tmp_path, "test", clock, rows, step)
    assert result["teacher_overlap_seconds"] == 60/1e9 and result["cpu_overlap_seconds"] is None
    assert result["balanced_uid_sha256"] == digest(rows) != result["source_uid_sha256"]
    with pytest.raises(RuntimeError):
        top.forward_receipt(tmp_path, "test", clock, ["x"]*2048, step)
    proof["calls"][0]["rows"][0] = 2
    write(tmp_path / f"scoring_step_{step}.json", proof)
    with pytest.raises(RuntimeError):
        top.verify_teachers(tmp_path, "test", step)


@pytest.mark.parametrize("case,method", [("single", "single_probe"), ("dual", "dual_probe"),
                                         ("d3", "split"), ("vanilla", "native")])
def test_trace_includes_all_publications_and_no_validation(tmp_path, case, method):
    import json
    _, req = inputs(tmp_path, case, method)
    folder = Path(req["folder"])
    groups = [[(str(node), str(gpu)) for gpu in range(8)] for node in range(req["nodes"])]
    events = []
    if req["nodes"] == 2:
        placement = scale_topology.check_placement(groups[0]+groups[1], groups[1], 2,
                                                   optimized_dual=method in top.HELPER)
        events.append(dict(stage="joint_placement", event="VERIFIED", nodes=2, auxiliary_ranks=[2]*4+[3]*4,
                           **placement))
    for step in range(170, req["limit"]+1):
        versions = [[i, step] for i in range(2*req["nodes"])]
        write(folder / f"sync_{step}.json", dict(identity="test", status="PASS", step=step, versions=versions,
                                                  replicas=2*req["nodes"], seconds=10))
        if step > 170:
            phases = ["student_generation", "student_sleep", "teachers_wake", "teacher_scoring", "teachers_sleep"]
            proof = teacher_proof(folder, step)
            uids = proof["source_uids"]
            if req["nodes"] == 1:
                phases.append("training_verifier")
                records = [dict(uid=uid) for uid in uids]
                write(folder / f"influence_verifier/step_{step}/scores.json", dict(records=records,
                      summary=dict(status="PASS", step=step, records_sha256=digest(records))))
            else:
                clock = dict(start_ns=1, end_ns=110, actor_start_ns=10, actor_end_ns=100)
                forward = top.forward_receipt(folder, "test", clock, uids, step)
                write(folder / f"dual_forward_{step}.json", dict(forward, balanced_uids=uids))
                events.append(dict(stage="joint_dispatch", event="VERIFIED", validation=False, step=step,
                              weight_step=step-1, prior_mean_response={} if step == 171 else dict.fromkeys(DOMAINS, 5),
                              response_tokens=10240, window=WINDOW, prompts_by_replica=[512]*4,
                              by_replica=[dict(rank=i, peak=20, active=0, work=0, prompts=512, first_s=1,
                                              last_s=60, response_tokens=2560) for i in range(4)]))
            metrics = {}
            if method in top.HELPER:
                from test_cost_engine import proof as peer_receipt
                metrics, workers = peer_receipt(step)
                events.append(dict(stage="cost_peer_idle", event="VERIFIED", step=step, workers=workers))
            events.extend(dict(stage=k, event="FINISH") for k in phases+["student_update"])
            write(folder / f"update_{step}.json", dict(identity="test", step=step, case=case, method=method,
                  optimizer_updates_per_rollout_batch=1, metrics=metrics,
                  domains={d:dict(prompts=512, response_tokens=2560) for d in DOMAINS}))
        if req["nodes"] == 2:
            events.append(dict(stage="joint_versions", event="VERIFIED", step=step, versions=versions))
        events.append(dict(stage="student_weight_sync", event="FINISH", step=step))
    p = folder / "phase_events.jsonl"
    p.write_text("".join(json.dumps(e)+"\n" for e in events))
    trace = top.verify_trace(req)
    assert trace["synchronized_versions"] == req["limit"] - 169
    assert trace["helper"] == (method in top.HELPER)
    assert trace["verifier_steps"] == (4 if req["nodes"] == 1 else 0)
    p.write_text(p.read_text()+json.dumps(dict(stage="validation_generation", event="START")))
    with pytest.raises(RuntimeError):
        top.verify_trace(req)


def test_cost_dispatch_binds_owner_rank_and_attempt(monkeypatch, tmp_path):
    from direct_verl import cost_control
    from d4_mopd import preflight
    from d4_teachers.common import file_sha
    m, req = inputs(tmp_path.resolve(), "single", "single_probe")
    req["manifest"] = m["manifest_path"]
    folder = Path(req["folder"])
    path = folder / "request.json"
    write(path, req)
    write(folder / "owner.json", dict(id="123.pbs", request_sha=file_sha(path)))
    monkeypatch.setenv("D4_MOPD_ATTEMPT", folder.name)
    monkeypatch.setenv("PBS_JOBID", "123.pbs")
    monkeypatch.setattr(cost_control, "inputs", lambda request: request == req)
    monkeypatch.setattr(preflight, "gpu_node", lambda manifest, f, i: (manifest, f, i))
    assert run.dispatch("gpu-node", path, req, 0) == (m["manifest_path"], folder, 0)
    with pytest.raises(RuntimeError, match="rank"):
        run.dispatch("gpu-node", path, req, 1)
    monkeypatch.setenv("PBS_JOBID", "mismatch")
    with pytest.raises(RuntimeError, match="owner"):
        run.dispatch("execute", path, req, None)
    monkeypatch.setenv("PBS_JOBID", "123.pbs")
    monkeypatch.setattr(run, "_execute", lambda req, root, folder: dict(status="PASS"))
    assert run.dispatch("execute", path, req, None)["status"] == "PASS"
    with pytest.raises(RuntimeError, match="Used"):
        run.dispatch("execute", path, req, None)
