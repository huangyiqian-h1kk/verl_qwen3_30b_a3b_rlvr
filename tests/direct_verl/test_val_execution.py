import os
from pathlib import Path
import sys

import pytest

from d4_mopd import DOMAINS
from d4_mopd.spec import load_spec
from d4_teachers.common import digest, file_sha, read, write
from direct_verl import plan, val_execution as ve
from direct_verl.control_worker import THREE_PREFIX, THREE_SCHEMA

VERL = Path(os.environ.get("D4_MOPD_VERL_SRC", Path(__file__).resolve().parents[3] / "upstream_verl"))
sys.path.append(str(VERL))


def evidence(tmp_path, arm, monkeypatch):
    base = tmp_path.resolve() / "data_mixture_rl_4d_direct_verl"
    release = base / "releases" / ("c" * 40)
    old = release.parent / ve.SOURCE
    for repo in (release, old):
        repo.mkdir(parents=True)
        (repo / "RELEASE_SHA").write_text(repo.name)
    monkeypatch.setattr(plan, "RELEASE", release)
    root = base / "campaigns" / (THREE_PREFIX + ve.SOURCE) / arm
    execution = base / "campaigns" / ("fast_validation_" + release.name) / arm
    root.mkdir(parents=True)
    manifest = base / "manifest.json"
    write(manifest, dict(identity=plan.joint.MANIFEST_ID))
    p = dict(root=str(root), schema=THREE_SCHEMA, arm=arm, revision=ve.SOURCE, release=str(old),
             sources=ve._source_digest(old), python=sys.executable, manifest=str(manifest),
             manifest_sha=file_sha(manifest), manifest_id=plan.joint.MANIFEST_ID,
             verl_src=str(VERL), upstream="upstream", sampler_identity=arm + "_sampler",
             tau=1e-5, probe_result_sha="probe", **plan.roots(root.parent, arm))
    p["identity"] = digest(p)
    write(root / "plan.json", p)
    (root / "agent.yaml").write_text(plan.joint.AGENT)
    monkeypatch.setitem(ve.PLAN_SHA, arm, file_sha(root / "plan.json"))
    monkeypatch.setattr(plan, "pins", lambda _: {"version": "origin"})
    probe = root.parent / "probe"
    write(probe / "plan.json", dict(arm="probe", identity="probe", root=str(probe),
          revision=ve.SOURCE, sources=p["sources"], release=str(old)))
    sha = file_sha(probe / "plan.json")
    monkeypatch.setitem(ve.PLAN_SHA, "probe", sha)
    proof = dict(start=0, limit=2, checkpoint=0, job=dict(queue="spot", name="0390_di_3probe"), result_sha="probe")
    write(probe / "guardian/state.json", dict(identity="probe", plan_sha=sha, status="DONE",
          stage="probe", checkpoint=0, passed=dict(probe=proof)))
    monkeypatch.setattr(ve.control, "_proof", lambda *args: dict(tau=1e-5))
    cfg = dict(physical_nodes=3, student_replicas=6, reward_gpus=8, student_gpus=8,
               teacher_gpus=8, optimizer_updates_per_rollout_batch=1, recipe="original")
    cpu = dict(status="PASS", identity=p["identity"], versions={"mock": "1"},
               reward={"status": "PASS"}, pins=plan.pins(VERL), replay=dict(arm=arm, steps=41,
               sampler_identity=p["sampler_identity"]), configs={f"3n_{k}": cfg for k in (4, 8, 200)})
    write(root / "cpu_preflight.json", cpu)
    (root / "cpu_config_3n_200.yaml").write_text("test")
    monkeypatch.setattr(ve, "_preflight", lambda *_: dict(original_recipe="original", val_batch_size=1024))
    return root, execution, root / "attempts" / ("d" * 32)


@pytest.mark.parametrize("arm", ["a", "b"])
def test_native_config(tmp_path, arm, monkeypatch):
    root, execution, folder = evidence(tmp_path, arm, monkeypatch)
    m = dict(spec=load_spec(), verl_src=str(VERL), max_prompt_tokens=4096,
             data={s: [str(tmp_path / (s+".parquet"))] for s in ("train","validation","test")},
             student={"path":"student"}, teachers={d:{"path":d} for d in DOMAINS},
             manifest_path=str(tmp_path/"manifest.json"), identity="vanilla")
    p = read(root / "plan.json")
    cpu = dict(configs=plan.validate_configs(m, p, root))
    req = ve._build(p, ve._binding(root, execution, p), folder, 8)
    req["folder"] = str(root / "cpu_config_3n_200")
    checks = ve._native(m, req, cpu)
    assert (checks["val_batch_size"], checks["nodes"], checks["train_batch_size"],
            checks["rollouts"], checks["context"]) == (1024, 3, 2048, 1, 65536)
    compose = plan.compose
    def changed(*args):
        c = compose(*args)
        c.trainer.total_epochs = 7
        return c
    monkeypatch.setattr(plan, "compose", changed)
    with pytest.raises(RuntimeError, match="Unexpected change"):
        ve._native(m, req, cpu)


@pytest.mark.parametrize("arm", ["a", "b"])
def test_immutable_bindings(tmp_path, arm, monkeypatch):
    root, execution, folder = evidence(tmp_path, arm, monkeypatch)
    before = {f: file_sha(f) for f in root.rglob("*") if f.is_file()}
    p = read(root / "plan.json")
    receipt = ve.prepare(root, execution)
    assert receipt["status"] == "PASS" and receipt["identity"] == p["identity"]
    with pytest.raises(RuntimeError):
        ve.prepare(root, execution)
    for start in (8, 10, 25, 120, 200):
        req = ve.request(execution, folder, start)
        assert req["start"] == start and req["job_name"] == f"0390_di_{arm}3"
        assert req["fast_validation"] is True and req["execution_sha"] == file_sha(execution / "execution.json")
        assert all(req[k] == v for k, v in p.items() if k not in ("revision", "sources", "release"))
        ve.verify_request(req)
    for start in (0, 4, 9, 19, 201, 10.0):
        with pytest.raises(RuntimeError):
            ve.request(execution, folder, start)
    for changes in (dict(fast_validation=1), dict(limit=100), dict(queue="reserved"), dict(nodes=4),
                    dict(root=str(execution)), dict(execution_sha="other"), dict(revision=ve.SOURCE),
                    dict(sampler_identity="other"), dict(tau=2e-5), dict(extra=1), dict(stage="probe")):
        with pytest.raises(RuntimeError):
            ve.verify_request({**req, **changes})
    assert before == {f: file_sha(f) for f in root.rglob("*") if f.is_file()}
    assert not folder.exists()


@pytest.mark.parametrize("target", ["execution", "source", "current", "cpu", "probe", "pins", "plan", "config"])
def test_drift(tmp_path, monkeypatch, target):
    root, execution, folder = evidence(tmp_path, "b", monkeypatch)
    ve.prepare(root, execution)
    req = ve.request(execution, folder, 15)
    if target == "probe":
        monkeypatch.setattr(ve.control, "_proof", lambda *args: dict(tau=0.1))
    elif target == "pins":
        monkeypatch.setattr(plan, "pins", lambda _: {})
    elif target in ("current", "source"):
        release = plan.RELEASE if target == "current" else plan.RELEASE.parent / ve.SOURCE
        (release / "direct_verl").mkdir()
        (release / "direct_verl/test.py").write_text("changed")
    elif target == "config":
        (root / "cpu_config_3n_200.yaml").write_text("changed")
    else:
        path = {"execution": execution / "execution.json", "cpu": root / "cpu_preflight.json",
                "plan": root / "plan.json"}[target]
        write(path, {**read(path), "identity": "other"})
    with pytest.raises(RuntimeError):
        ve.verify_request(req)


def test_foreign_and_failed_preflight(tmp_path, monkeypatch):
    root, execution, folder = evidence(tmp_path, "a", monkeypatch)
    with pytest.raises(RuntimeError):
        ve.prepare(root, execution.with_name("b"))
    with pytest.raises(RuntimeError):
        ve.prepare(root, root)
    def failed(*args):
        raise RuntimeError("Invalid config")
    monkeypatch.setattr(ve, "_preflight", failed)
    with pytest.raises(RuntimeError, match="Invalid config"):
        ve.prepare(root, execution)
    assert not (execution / "execution.json").exists()
    assert not folder.exists()
