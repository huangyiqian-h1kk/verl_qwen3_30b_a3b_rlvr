"""Optimized Direct A/B share production histories, but only a released arm can take SPOT."""
import os
import pwd
import socket
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from d3_mopd.pbs import active, read, sha, write
from d4_mopd import DOMAINS, preflight
from d4_mopd.spec import load_spec
from d4_teachers.common import digest
import direct_verl
from direct_verl import control_worker as cw, plan, priority_worker as pw, runtime, scale_topology, val_execution as ve
from test_priority_worker import campaign, grant, register
from test_val_execution import VERL, evidence


@pytest.fixture
def spot(campaign, monkeypatch):
    a, vc, root, f, _ = campaign
    step = {"a": 95, "b": 85}[a]
    execution = pw.EXEC / a
    path = execution / "execution.json"
    original = read(path)
    original.pop("sha256")
    original["config"].update(nodes=3, student_replicas=6, train_batch_size=2048, context=65536,
                              rollouts=1, config_digest="a" * 64)
    old = read(pw.BASE / a / "execution.json")
    write(pw.BASE / a / "execution.json", dict(old, config=original["config"]))
    original["dual_config"] = dict(original["config"], nodes=2, student_replicas=4, config_digest="b" * 64)
    original["optimized_config"] = dict(original["dual_config"], config_digest="c" * 64)
    write(path, dict(original, sha256=digest(original)))
    route = execution / "optimized_dual.json"
    monkeypatch.setattr(direct_verl, "spot_route", SimpleNamespace(require=lambda key: sha(
        pw.EXEC / key / "optimized_dual.json")), raising=False)
    with pytest.raises(RuntimeError):
        pw.info(a, f, dual=True, optimized_dual=True)
    write(route, {"arm": a})
    info = pw.info(a, f, dual=True, optimized_dual=True)
    job = register(f, info, pw.render(info))
    write(execution / "spot.json", dict(job=job))
    write(pw.BASE / a / "state.json", dict(status="STANDBY"))
    write(pw.BASE / a / "reserved.json", dict(status="RETIRED"))
    req = ve.request(execution, f, step, queue="spot", dual_training=True, optimized_dual=True)
    return a, root, f, info, job, req


def test_spot_approval_and_layout(spot):
    a, root, f, info, job, req = spot
    name = f"0390_di_{a}2s"
    assert info["name"] == req["job_name"] == name and info["optimized_dual"] is True
    assert pw.bound(a, job) == f
    script = pw.render(info)
    for directive in ("-q rt_HF", "-l select=2", "-l walltime=24:00:00", "-N " + name):
        assert "#PBS " + directive + "\n" in script
    assert "RTYPE" not in script and "priority_worker optimized --attempt" in script
    for invalid in (dict(queue="reserved"), dict(dual_training=False), dict(after="1.pbs1")):
        with pytest.raises(RuntimeError):
            pw.render(dict(info, **invalid))
    assert cw.allocation(req) == (2, 24) and plan.request_nodes(req) == 2
    ve.verify_request(req)
    reserved = ve.request(pw.EXEC / a, f, req["start"], queue="reserved", dual_training=True)
    assert req == dict(reserved, queue="spot", job_name=name, optimized_dual=True)
    for patch in (dict(optimized_dual=1), dict(optimized_dual=False), dict(dual_training=False),
                  dict(dual_recovery=True), dict(queue="reserved"), dict(arm="probe"),
                  dict(stage="qualify8"), dict(nodes=3), dict(hours=3), dict(start=44),
                  dict(job_name=cw.DUAL_TRAIN_NAMES[a]), dict(fast_validation=False)):
        for check in (cw.allocation, plan.request_nodes, ve.verify_request):
            with pytest.raises(RuntimeError):
                check(dict(req, **patch))
    write(pw.EXEC / a / "optimized_dual.json", dict(arm="crossed"))
    with pytest.raises(RuntimeError):
        pw.bound(a, job)


def test_grant_at_latest_checkpoint_after_reserved_and_dispatch_both_ranks(spot, monkeypatch):
    a, root, f, info, job, req = spot
    monkeypatch.setattr(pw.pbs, "ACCOUNT", pwd.getpwuid(os.getuid()).pw_name)
    hosts = f / "nodes"
    write(hosts, socket.gethostname() + "\nnode002\nnode002\n")
    monkeypatch.setenv("PBS_NODEFILE", str(hosts))
    monkeypatch.setenv("PBS_JOBNAME", info["name"])
    monkeypatch.setenv("PBS_QUEUE", "rt_HF")
    monkeypatch.setattr(pw.receipts, "latest", lambda *_: req["start"] + 5)
    latest = ve.request(pw.EXEC / a, f, req["start"] + 5, dual_training=True, optimized_dual=True)
    grant(f, latest)
    write(pw.BASE / a / "reserved.json", dict(job={"id": "2.pbs1"}))
    with pytest.raises(RuntimeError, match="Reserved ticket"):
        pw.verify_grant(latest)
    write(pw.BASE / a / "reserved.json", dict(status="RETIRED"))
    pw.verify_grant(latest)
    with pytest.raises(RuntimeError):
        pw.verify_grant(req)
    launched = []

    def mpi(folder, request, lease, client):
        assert active(root / "guardian/writer.lock")
        assert read(folder / "owner.json")["request_sha"] == sha(f / "request.json")
        launched.append(request)
        return 0

    monkeypatch.setattr(cw, "run_mpi", mpi)
    monkeypatch.setattr(sys, "argv", ["worker", "optimized", "--attempt", str(f)])
    assert pw.main() == 0
    assert launched == [latest] and not active(root / "guardian/writer.lock")
    execute, gpu = Mock(), Mock()
    monkeypatch.setattr(runtime, "execute", execute)
    monkeypatch.setattr(preflight, "gpu_node", gpu)
    for rank in (0, 1):
        monkeypatch.setattr(sys, "argv", ["runtime", "gpu-node", "--request", str(f / "request.json"),
                                          "--rank", str(rank)])
        runtime.main()
        gpu.assert_called_with(latest["manifest"], f, rank)
    monkeypatch.setattr(sys, "argv", ["runtime", "execute", "--request", str(f / "request.json")])
    runtime.main()
    execute.assert_called_once_with(latest)
    write(f / "revoked.json", {})
    with pytest.raises(RuntimeError):
        runtime.main()
    execute.assert_called_once()


def test_separate_config_proof_required(spot):
    a, root, f, info, job, req = spot
    path = pw.EXEC / a / "execution.json"
    proof = read(path)
    proof.pop("sha256")
    for bad in (None, proof["dual_config"], dict(proof["optimized_config"], rollouts=4)):
        edited = dict(proof, optimized_config=bad)
        write(path, dict(edited, sha256=digest(edited)))
        with pytest.raises(RuntimeError):
            ve.request(path.parent, f, req["start"], dual_training=True, optimized_dual=True)


@pytest.mark.parametrize("arm,step", [("a", 95), ("b", 85)])
def test_optimized_native_recipe(tmp_path, monkeypatch, arm, step):
    root, execution, folder = evidence(tmp_path, arm, monkeypatch)
    m = dict(spec=load_spec(), verl_src=str(VERL), max_prompt_tokens=4096,
             data={s: [str(tmp_path / (s + ".parquet"))] for s in ("train", "validation", "test")},
             student={"path": "student"}, teachers={d: {"path": d} for d in DOMAINS},
             manifest_path=str(tmp_path / "manifest.json"), identity="original")
    p = read(root / "plan.json")
    cpu = dict(configs=plan.validate_configs(m, p, root))
    binding = ve._binding(root, execution, p)
    req = ve._build(p, binding, root / "attempts" / "cpu_config_3n_200", ve.DUAL_FIRST_STEP[arm],
                    dual_training=True, optimized_dual=True)
    proof = ve._native(m, req, cpu)
    assert proof["nodes"] == 2 and proof["student_replicas"] == 4
    with scale_topology.install():
        cfg = plan.compose(m, dict(req, folder=str(folder), start=step))
        assert cfg.mopd.optimized_dual is True and cfg.mopd.dual_training is True
        assert not cfg.mopd.get("dual_recovery") and not cfg.mopd.three_spot
        assert cfg.mopd.segment_start == step and cfg.mopd.segment_limit == 200
        assert cfg.trainer.default_local_dir == str(root / "checkpoints")
        assert cfg.mopd.direct_tau == (p["tau"] if arm == "a" else 0)
        assert (cfg.data.train_batch_size, cfg.data.val_batch_size, cfg.actor_rollout_ref.rollout.n,
                cfg.actor_rollout_ref.rollout.max_model_len) == (2048, 1024, 1, 65536)
