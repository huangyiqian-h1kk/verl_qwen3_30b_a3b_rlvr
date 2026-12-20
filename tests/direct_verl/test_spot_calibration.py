"""Local controller receipts only. No PBS, GPU, remote or process launches."""
from unittest.mock import Mock, patch

import pytest

from d3_mopd.pbs import read, sha, write
from d4_teachers.common import digest
from direct_verl import calibration as c, campaign as manager, control_worker, plan
from test_flex_calibration import campaign


@pytest.fixture
def probes(campaign, monkeypatch):
    base, original = campaign
    release = base.parent.parent / "releases" / ("c" * 40)
    write(release / "RELEASE_SHA", release.name)
    monkeypatch.setattr(plan, "RELEASE", release)
    monkeypatch.setattr(plan, "sources", lambda: "new-training-code")
    manifest = base.parent.parent / "manifest.json"

    def spot(arm="single_probe", tau=2e-5, utc="2026-12-20T07:00:00+00:00", **changes):
        root = base / "spot" / arm
        folder = root / "attempts" / "spot-test"
        p = dict(arm=arm, root=str(root), revision=release.name, release=str(release), sources=plan.sources(),
                 schema=plan.schema(arm), reserve_bytes=plan.RESERVE[arm], tau=None, probe_result_sha=None,
                 manifest=str(manifest), manifest_sha=sha(manifest), manifest_id=plan.joint.MANIFEST_ID,
                 upstream="/upstream", peer_root="/peer", python="/python", verl_src="/verl",
                 sampler_identity="probe-sampler", **plan.roots(root.parent, arm))
        p.update(changes)
        p["identity"] = identity = digest(p)
        write(root / "plan.json", p)
        write(root / "agent.yaml", plan.joint.AGENT)
        write(root / "cpu_preflight.json", dict(status="PASS", identity=identity, pins={"test": "pinned"},
              reward=dict(status="PASS"), replay=dict(status="PASS", sampler_identity=p["sampler_identity"],
              arm="probe", steps=2, training_rows=40000, validation_rows=1024)))
        ps = sha(root / "plan.json")
        name = control_worker.SPOT_NAMES[arm]
        req = dict(p, stage="probe", start=0, limit=2, folder=str(folder), job_name=name, queue="spot",
                   nodes=c.LAYOUTS[arm], hours=control_worker.hours_for_arm(arm), plan_sha=ps)
        write(folder / "request.json", req)
        write(folder / "stage.pbs", control_worker.render(req))
        job = dict(folder=str(folder), name=name, id="456.pbs1", queue="spot",
                   request_sha=sha(folder / "request.json"), script_sha=sha(folder / "stage.pbs"))
        write(folder / "spot_grant.json", dict(id=job["id"], request_sha=job["request_sha"]))
        write(folder / "owner.json", dict(id=job["id"], request_sha=job["request_sha"]))
        write(folder / "submitted.json", dict(id=job["id"]))
        write(folder / "resume.json", dict(identity=identity, step=0, model_optimizer_scheduler_rng_and_loader=False))
        write(folder / "curriculum_resume.json", dict(identity=identity, step=0))
        write(folder / "driver_done.json", dict(identity=identity, step=2, start=0))
        write(folder / "update_2.json", dict(direct=dict(probe_tau=tau)))
        nodes = [dict(devices=list(range(8))) for _ in range(req["nodes"])]
        write(folder / "result.json", dict(status="PASS", tau=tau, identity=identity, step=2, start=0,
              physical_gpu_memory=dict(nodes=nodes)))
        rs = sha(folder / "result.json")
        write(folder / "outcome.json", dict(id=job["id"], rc=0, signals=[], result_sha=rs))
        proof = dict(checkpoint=0, start=0, limit=2, stage="probe", reason="PASS", plan_sha=ps,
                     folder=str(folder), result_sha=rs, job=job, utc=utc, pbs=dict(job_state="F", Exit_status=0))
        write(folder / "terminal.json", proof)
        write(root / "guardian" / "state.json", dict(checkpoint=0, stage="probe", status="DONE",
              identity=identity, plan_sha=ps, passed=dict(probe=proof)))
        return folder, dict(tau=tau, probe_result_sha=rs)

    return base, original, spot


@pytest.mark.parametrize("arm", ["single_probe", "probe"])
def test_spot_approval_stays_frozen_and_shared(probes, arm):
    base, original, spot = probes
    folder, selected = spot(arm)
    assert c.eligible(base) == {c.LAYOUTS[arm]}
    assert c.choose(base) == selected
    saved = read(base / c.FILE)
    assert saved["source"] == "spot/" + arm and saved["queue"] == "spot"
    assert not (base / "spot" / c.FILE).exists()
    assert c.binding(base / "probe") == c.binding(base / "spot" / arm) == selected
    for layout in c.LAYOUTS:
        original(layout, utc="2026-12-20T06:00:00+00:00")
    assert c.eligible(base) == {1, 2}
    assert c.choose(base) == selected and read(base / c.FILE) == saved
    source = c.source_plan(base)
    assert source["root"] == str(folder.parent.parent)
    for training_arm in ("a", "b"):
        training = dict(arm=training_arm, root=str(base / training_arm), schema=plan.schema(training_arm),
                        **selected, **plan.roots(base, training_arm),
                        **{k: source[k] for k in (*c.COMMON, "release", "revision", "sources")})
        c.validate_training(training)
        with pytest.raises(RuntimeError):
            c.validate_training(dict(training, revision="unreviewed"))
    write(folder / "terminal.json", {})
    with pytest.raises(RuntimeError):
        c.choose(base)


def test_existing_v1_marker_remains_unchanged_after_new_layouts(probes):
    base, original, spot = probes
    _, selected = original()
    assert c.choose(base) == selected
    before = (base / c.FILE).read_bytes()
    spot("probe")
    spot("single_probe")
    original("probe")
    assert c.choose(base) == selected and c.eligible(base) == {1, 2}
    assert (base / c.FILE).read_bytes() == before
    assert c.source_plan(base)["root"] == str(base / "single_probe")


@pytest.mark.parametrize("field", ["revision", "release", "sources"])
def test_spot_must_use_exact_training_release(probes, field):
    base, _, spot = probes
    spot(**{field: "/foreign"})
    with pytest.raises(RuntimeError):
        c.choose(base)
    assert not (base / c.FILE).exists()


def test_recheck_release_marker_and_cpu_evidence(probes):
    base, _, spot = probes
    spot()
    c.choose(base)
    marker = plan.RELEASE / "RELEASE_SHA"
    write(marker, "other")
    with pytest.raises(RuntimeError):
        c.binding(base / "single_probe")
    write(marker, plan.RELEASE.name)
    cpu = base / "spot/single_probe/cpu_preflight.json"
    write(cpu, dict(read(cpu), status="FAIL"))
    with pytest.raises(RuntimeError):
        c.choose(base)


def test_reject_mixed_inputs_even_for_same_layout(probes):
    base, original, spot = probes
    original()
    spot(peer_root="/foreign")
    with pytest.raises(RuntimeError, match="different inputs"):
        c.eligible(base)


@pytest.mark.parametrize("file", ["spot_grant.json", "spot_exit.json", "revoked.json"])
def test_only_a_granted_spot_probe_can_supply_the_scale(probes, file):
    base, _, spot = probes
    folder, _ = spot()
    write(folder / file, dict(id="foreign"))
    with pytest.raises(RuntimeError, match="grant"):
        c.choose(base)
    assert not (base / c.FILE).exists()


def test_spot_declared_but_not_approved_keeps_waiting(probes):
    base, _, _ = probes
    for arm in c.LAYOUTS:
        write(base / arm / "guardian/state.json", dict(status="BLOCKED"))
    with patch.object(manager, "prepare") as prepare:
        write(base / "spot/probe/guardian/state.json", dict(status="OPEN"))
        status, states = manager.flex_cycle(base, base / "log")
        assert status == "DIAGNOSTICS" and states["spot_probe"] == "OPEN"
        assert states["spot_single_probe"] == "PENDING"
        for arm in c.LAYOUTS:
            write(base / "spot" / arm / "guardian/state.json", dict(status="BLOCKED"))
        assert manager.flex_cycle(base, base / "log")[0] == "BLOCKED"
        prepare.assert_not_called()


def test_flex_controller_prepares_only_shared_training_roots(probes):
    base, _, spot = probes
    _, bound = spot("probe")
    guardian = Mock(flexible=True, plan=bound)
    guardian.load.return_value = {"status": "READY"}
    with patch.object(manager, "prepare") as prepare, patch.object(manager, "spawn"), \
            patch.object(manager, "Guardian", return_value=guardian) as make_guardian:
        status, states = manager.flex_cycle(base, base / "log")
    assert status == "RUNNING" and states["spot_probe"] == "DONE"
    assert [call.args[0] for call in make_guardian.call_args_list] == [base / "a", base / "b"]
    for call in prepare.call_args_list:
        assert call.args[0] == base and call.args[1] == c.source_plan(base) and call.args[-1] == bound
