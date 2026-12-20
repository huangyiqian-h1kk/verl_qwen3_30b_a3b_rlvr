"""A/B can import a completed three-node calibration, never its optimizer state."""
from pathlib import Path

import pytest

from d3_mopd.pbs import read, sha, write
from d4_teachers.common import digest
from direct_verl import control_worker as worker, plan, receipts, three_binding as binding


@pytest.fixture(params=("a", "b"))
def imported(tmp_path, request, monkeypatch):
    arm = request.param
    directory = tmp_path.resolve()
    old_release = directory / "releases" / binding.SOURCE
    fresh_release = directory / "releases" / ("c" * 40)
    write(old_release / "RELEASE_SHA", binding.SOURCE)
    write(fresh_release / "RELEASE_SHA", fresh_release.name)
    monkeypatch.setattr(plan, "RELEASE", fresh_release)
    monkeypatch.setattr(binding, "SOURCE_FILES", plan.sources(old_release))
    old_base = directory / "campaigns" / (worker.THREE_PREFIX + binding.SOURCE)
    base = directory / "campaigns" / (binding.PREFIX + fresh_release.name)
    root = base / arm
    cpu_conf = dict(physical_nodes=3, student_replicas=6, teacher_gpus=8, student_gpus=8,
                    reward_gpus=8, optimizer_updates_per_rollout_batch=1, recipe="identical")
    common = dict(schema=worker.THREE_SCHEMA, manifest="/manifest", manifest_id="manifest",
                  manifest_sha="input", peer_root="/peer", upstream="/upstream",
                  python="/python", verl_src="/verl")
    plans = {}

    def register(name, release, base):
        probe = name == "probe"
        path = base / name
        p = dict(**common, root=str(path), arm=name, revision=release.name, release=str(release),
                 sources=plan.sources(release), reserve_bytes=plan.RESERVE[name], **plan.roots(base, name),
                 sampler_identity="sampler_" + name, tau=None if probe else binding.TAU,
                 probe_result_sha=None if probe else binding.PROBE_RESULT)
        p["identity"] = digest(p)
        write(path / "plan.json", p)
        evidence = dict(status="PASS", identity=p["identity"], pins={"code": "pinned"}, versions={},
                        reward=dict(status="PASS"), configs=dict.fromkeys(
                            ["2"] if probe else ["3n_4", "3n_8", "3n_200"], cpu_conf),
                        replay=dict(arm=name, sampler_identity=p["sampler_identity"], status="PASS",
                                    steps=2 if probe else 41))
        write(path / "cpu_preflight.json", evidence)
        if release == old_release:
            plans[name] = sha(path / "plan.json")
        return p

    probe = register("probe", old_release, old_base)
    identity = probe["identity"]
    monkeypatch.setattr(binding, "PROBE_IDENTITY", identity)
    monkeypatch.setattr(binding, "SOURCE_PLANS", plans)
    folder = old_base / "probe/attempts/probe1"
    jid = binding.PROBE_JOB
    req = dict(probe, stage="probe", start=0, limit=2, folder=str(folder), nodes=3, hours=6,
               job_name=worker.THREE_NAMES["probe"]["probe"], queue="spot", plan_sha=plans["probe"])
    write(folder / "request.json", req)
    write(folder / "stage.pbs", worker.render(req))
    job = dict(folder=str(folder), name=req["job_name"], id=jid, queue="spot",
               request_sha=sha(folder / "request.json"), script_sha=sha(folder / "stage.pbs"))
    write(folder / "owner.json", dict(id=jid, request_sha=job["request_sha"]))
    write(folder / "submitted.json", dict(id=jid))
    write(folder / "resume.json", dict(identity=identity, step=0, model_optimizer_scheduler_rng_and_loader=False))
    write(folder / "curriculum_resume.json", dict(identity=identity, step=0))
    write(folder / "driver_done.json", dict(identity=identity, step=2, start=0))
    write(folder / "update_2.json", dict(direct=dict(probe_tau=binding.TAU)))
    write(folder / "result.json", dict(status="PASS", tau=binding.TAU, identity=identity, step=2, start=0,
                                       physical_gpu_memory=dict(nodes=[dict(devices=list(range(8)))] * 3)))
    result_sha = sha(folder / "result.json")
    monkeypatch.setattr(binding, "PROBE_RESULT", result_sha)
    write(folder / "outcome.json", dict(id=jid, rc=0, signals=[], result_sha=result_sha))
    proof = dict(checkpoint=0, start=0, limit=2, stage="probe", reason="PASS", plan_sha=plans["probe"],
                 folder=str(folder), result_sha=result_sha, job=job, pbs=dict(job_state="F", Exit_status=0))
    write(folder / "terminal.json", proof)
    write(old_base / "probe/guardian/state.json", dict(checkpoint=0, stage="probe", status="DONE",
          identity=identity, plan_sha=plans["probe"], passed=dict(probe=proof)))
    # The native trace suite checks the independent teacher/verifier records.
    monkeypatch.setattr(receipts, "verify_trace", lambda folder, req: None)
    register(arm, old_release, old_base)
    assert binding.binding(root) == dict(tau=binding.TAU, probe_result_sha=result_sha)
    return register(arm, fresh_release, base), folder


def test_only_original_probe_and_matching_arm(imported):
    fresh, folder = imported
    root = Path(fresh["root"])
    assert not (root.parent / "probe").exists()
    assert binding.is_race(fresh)
    binding.validate_source(fresh)
    for q in ("spot", "reserved"):
        assert plan.request_nodes(dict(fresh, queue=q, nodes=3)) == 3
    for forbidden in (dict(nodes=2, queue="reserved"), dict(nodes=3, queue="invalid")):
        with pytest.raises(RuntimeError):
            plan.request_nodes(dict(fresh, **forbidden))
    for altered in (dict(tau=1.), dict(probe_result_sha="foreign"), dict(arm="probe"),
                    dict(sampler_identity="changed"), dict(manifest_sha="other")):
        with pytest.raises(RuntimeError):
            binding.validate_source(dict(fresh, **altered))
    with pytest.raises(RuntimeError):
        plan.campaign_schema(root.parent, "probe")
    write(folder / "terminal.json", {})
    with pytest.raises(RuntimeError):
        binding.validate_source(fresh)


@pytest.mark.parametrize("source", ["result", "replay", "release", "indirect"])
def test_reject_changed_provenance(imported, source):
    fresh, folder = imported
    root = Path(fresh["root"])
    if source == "result":
        write(folder / "result.json", dict(read(folder / "result.json"), tau=1.))
    elif source == "replay":
        path = root / "cpu_preflight.json"
        write(path, dict(read(path), replay={}))
    elif source == "release":
        write(plan.RELEASE.parent / binding.SOURCE / "direct_verl/engine.py", "changed")
        with pytest.raises(RuntimeError):
            binding.binding(root)
        return
    else:
        path = folder.parents[2] / fresh["arm"] / "plan.json"
        path.rename(path.with_suffix(".original"))
        path.symlink_to(path.with_suffix(".original"))
    with pytest.raises(RuntimeError):
        binding.validate_source(fresh)
