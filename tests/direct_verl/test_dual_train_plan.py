"""Both Direct arms may resume their production checkpoints on a two-node Reserved allocation."""
import pytest

from d4_mopd import DOMAINS
from d4_mopd.spec import load_spec
from d4_teachers.common import digest, file_sha, read, write
from direct_verl import control_worker as cw, plan, scale_topology, val_execution as ve
from test_val_execution import VERL, evidence


@pytest.fixture
def prepared(tmp_path, monkeypatch, request):
    root, execution, folder = evidence(tmp_path, getattr(request, "param", "a"), monkeypatch)
    old = dict(nodes=3, student_replicas=6, train_batch_size=2048, context=65536, rollouts=1,
               val_batch_size=1024, original_recipe="original", config_digest="a" * 64)
    dual = dict(old, nodes=2, student_replicas=4, config_digest="b" * 64)
    monkeypatch.setattr(ve, "_preflight", lambda *_: dict(old, dual_config=dual))
    proof = ve.prepare(root, execution)
    assert proof["config"] == old and proof["dual_config"] == dual
    return execution, folder


@pytest.mark.parametrize("prepared", ["a", "b"], indirect=True)
def test_dual_keeps_trajectory_and_original_spot(prepared):
    execution, folder = prepared
    arm = execution.name
    name = f"0390_di_{arm}2r"
    first = 55 if arm == "a" else 80
    with pytest.raises(RuntimeError):
        ve.request(execution, folder, first - 5, queue="reserved", dual_training=True)
    for step in (first, first + 5, 195, 200):
        req = ve.request(execution, folder, step, queue="reserved", dual_training=True)
        original = ve.request(execution, folder, step)
        assert req == dict(original, dual_training=True, nodes=2, queue="reserved", job_name=name)
        assert cw.three_spot(req) and cw.allocation(req) == (2, 24) and plan.request_nodes(req) == 2
        assert req["execution_sha"] == file_sha(execution / "execution.json")
        assert "#PBS -l select=2\n" in cw.render(req) and f"#PBS -N {name}\n" in cw.render(req)
        assert cw.allocation(original) == (3, 24)
        with pytest.raises(RuntimeError):
            cw.allocation(dict(req, job_name="0390_di_b2r" if arm == "a" else "0390_di_a2r"))
        ve.verify_request(req)
        ve.verify_request(original)
    assert not folder.exists()


@pytest.mark.parametrize("edit", [
    dict(start=50), dict(start=56), dict(start=205), dict(start=55.0), dict(limit=56),
    dict(nodes=3), dict(nodes=True), dict(hours=3), dict(queue="spot"), dict(job_name="0390_di_a3r"),
    dict(dual_training=False), dict(dual_training=1), dict(dual_recovery=True), dict(fast_validation=False),
    dict(validation_only=True), dict(arm="b"), dict(stage="qualify8"), dict(flex=True),
    dict(preflight_race=True), dict(schema="direct-verl-flex-r1-v2"),
])
def test_dual_rejects_changed_allocation(prepared, edit):
    execution, folder = prepared
    req = ve.request(execution, folder, 55, queue="reserved", dual_training=True)
    for check in (cw.allocation, plan.request_nodes, ve.verify_request):
        with pytest.raises(RuntimeError):
            check(dict(req, **edit))


@pytest.mark.parametrize("arm", ["a", "b"])
def test_requires_separate_cpu_proof_and_reserved_arm(tmp_path, monkeypatch, arm):
    root, execution, folder = evidence(tmp_path, arm, monkeypatch)
    ve.prepare(root, execution)
    with pytest.raises(RuntimeError, match="two-node CPU proof"):
        ve.request(execution, folder, 80, queue="reserved", dual_training=True)
    with pytest.raises(RuntimeError):
        ve.request(execution, folder, 55, dual_training=True)
    assert cw.allocation(ve.request(execution, folder, 55)) == (3, 24)


def test_reject_changed_dual_proof(prepared):
    execution, folder = prepared
    path = execution / "execution.json"
    record = read(path)
    record.pop("sha256")
    record["dual_config"]["student_replicas"] = 6
    write(path, dict(record, sha256=digest(record)))
    with pytest.raises(RuntimeError, match="two-node CPU proof"):
        ve.request(execution, folder, 55, queue="reserved", dual_training=True)


@pytest.mark.parametrize("arm,first", [("a", 55), ("b", 80)])
def test_native_dual_only_changes_layout_and_start(tmp_path, monkeypatch, arm, first):
    root, execution, folder = evidence(tmp_path, arm, monkeypatch)
    manifest = dict(spec=load_spec(), verl_src=str(VERL), max_prompt_tokens=4096,
                    data={s: [str(tmp_path / (s + ".parquet"))] for s in ("train", "validation", "test")},
                    student={"path": "student"}, teachers={d: {"path": d} for d in DOMAINS},
                    manifest_path=str(tmp_path / "manifest.json"), identity="original")
    p = read(root / "plan.json")
    cpu = dict(configs=plan.validate_configs(manifest, p, root))
    binding = ve._binding(root, execution, p)
    original = ve._build(p, binding, folder, 8)
    original["folder"] = str(root / "cpu_config_3n_200")
    three = ve._native(manifest, original, cpu)
    req = ve._build(p, binding, root / "attempts" / "cpu_config_3n_200", first,
                    queue="reserved", dual_training=True)
    dual = ve._native(manifest, req, cpu)
    ve._check_dual_config(three, dual)
    assert dual["student_replicas"] == 4 and dual["nodes"] == 2
    with scale_topology.install():
        cfg = plan.compose(manifest, dict(req, folder=str(folder), start=first + 5))
        assert cfg.mopd.dual_training and cfg.mopd.three_spot is False and cfg.mopd.scale_nodes == 2
        assert cfg.trainer.default_local_dir == str(root / "checkpoints")
        assert cfg.mopd.direct_tau == (p["tau"] if arm == "a" else 0) and cfg.mopd.segment_start == first + 5
    compose = plan.compose

    def changed(*args):
        cfg = compose(*args)
        cfg.trainer.total_epochs = 7
        return cfg

    monkeypatch.setattr(plan, "compose", changed)
    with pytest.raises(RuntimeError, match="Unexpected change"):
        ve._native(manifest, req, cpu)
