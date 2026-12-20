"""Cross-release admission of the isolated single-node retry. No real PBS calls."""
from unittest.mock import patch

import pytest

from d3_mopd.pbs import read, sha, write
from d4_teachers.common import digest
from direct_verl import calibration as c, campaign as manager, control_worker as worker, plan
from test_flex_calibration import campaign
from test_spot_calibration import probes


def repaired(base, queue="reserved", **changes):
    """Create a complete bound receipt, using the native script renderer and terminal checks."""
    root = base / c.REPAIR
    if queue == "spot":
        root = root / "spot"
    arm = "single_probe"
    root = root / arm
    folder = root / "attempts" / "new"
    manifest = base.parent.parent / "manifest.json"
    release = plan.RELEASE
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
    name = worker.SPOT_NAMES[arm] if queue == "spot" else worker.NAMES[arm]["probe"]
    req = dict(p, stage="probe", start=0, limit=2, folder=str(folder), job_name=name, queue=queue,
               nodes=1, hours=worker.hours_for_arm(arm), plan_sha=ps)
    write(folder / "request.json", req)
    write(folder / "stage.pbs", worker.render(req))
    job = dict(folder=str(folder), name=name, id="777.pbs1", queue=queue,
               request_sha=sha(folder / "request.json"), script_sha=sha(folder / "stage.pbs"))
    if queue == "spot":
        write(folder / "spot_grant.json", dict(id=job["id"], request_sha=job["request_sha"]))
    write(folder / "owner.json", dict(id=job["id"], request_sha=job["request_sha"]))
    write(folder / "submitted.json", dict(id=job["id"]))
    write(folder / "resume.json", dict(identity=identity, step=0, model_optimizer_scheduler_rng_and_loader=False))
    write(folder / "curriculum_resume.json", dict(identity=identity, step=0))
    write(folder / "driver_done.json", dict(identity=identity, step=2, start=0))
    write(folder / "update_2.json", dict(direct=dict(probe_tau=3e-5)))
    write(folder / "result.json", dict(status="PASS", tau=3e-5, identity=identity, step=2, start=0,
          physical_gpu_memory=dict(nodes=[dict(devices=list(range(8)))])))
    rs = sha(folder / "result.json")
    write(folder / "outcome.json", dict(id=job["id"], rc=0, signals=[], result_sha=rs))
    proof = dict(checkpoint=0, start=0, limit=2, stage="probe", reason="PASS", plan_sha=ps,
                 folder=str(folder), result_sha=rs, job=job, utc="2026-12-20T09:00:00+00:00",
                 pbs=dict(job_state="F", Exit_status=0))
    write(folder / "terminal.json", proof)
    write(root / "guardian" / "state.json", dict(checkpoint=0, stage="probe", status="DONE",
          identity=identity, plan_sha=ps, passed=dict(probe=proof)))
    return root, dict(tau=3e-5, probe_result_sha=rs)


def training(base, bound, source):
    return dict(arm="a", root=str(base / "a"), schema=plan.schema("a"), **bound, **plan.roots(base, "a"),
                **{k: source[k] for k in c.COMMON}, release=str(plan.RELEASE),
                revision=plan.RELEASE.name, sources=plan.sources())


@pytest.mark.parametrize("queue", ["reserved", "spot"])
def test_repaired_first_preserves_historical_block_and_resolves_shared_binding(probes, queue):
    base, original, _ = probes
    failed = base / "single_probe/guardian/state.json"
    write(failed, dict(status="BLOCKED"))
    root, selected = repaired(base, queue)
    assert c.choose(base) == c.binding(root) == c.binding(base / "probe") == selected
    record = read(base / c.FILE)
    assert record["source"] == str(root.relative_to(base)) and record["queue"] == queue
    assert c.eligible(base) == {1} and read(failed)["status"] == "BLOCKED"
    original("probe")
    assert c.eligible(base) == {1, 2} and c.choose(base) == selected
    tr = training(base, selected, c.source_plan(base))
    c.validate_training(tr)
    with pytest.raises(RuntimeError):
        c.validate_training(dict(tr, sources="foreign"))


@pytest.mark.parametrize("queue", ["reserved", "spot"])
def test_late_repair_adds_one_node_without_changing_scale(probes, queue):
    base, original, _ = probes
    _, selected = original("probe")
    assert c.choose(base) == selected and c.eligible(base) == {2}
    before = (base / c.FILE).read_bytes()
    root, _ = repaired(base, queue)
    assert c.eligible(base) == {1, 2} and c.binding(root) == c.choose(base) == selected
    assert before == (base / c.FILE).read_bytes()
    if queue == "spot":
        write(root / "attempts/new/revoked.json", {})
        with pytest.raises(RuntimeError, match="grant"):
            c.eligible(base)


@pytest.mark.parametrize("queue", ["reserved", "spot"])
def test_repaired_must_not_use_either_legacy_release(probes, queue):
    base, _, _ = probes
    revision, sources = next(iter((c.PROBE_RELEASES if queue == "reserved" else c.LEGACY_SPOT_RELEASES).items()))
    release = plan.RELEASE.parent / revision
    write(release / "RELEASE_SHA", revision)
    repaired(base, queue, release=str(release), revision=revision, sources=sources)
    with pytest.raises(RuntimeError, match="Unapproved"):
        c.choose(base)


def test_legacy_spot_accepts_only_pinned_source_and_current_training(probes):
    base, _, spot = probes
    revision, sources = next(iter(c.LEGACY_SPOT_RELEASES.items()))
    release = plan.RELEASE.parent / revision
    write(release / "RELEASE_SHA", revision)
    spot("probe", release=str(release), revision=revision, sources="foreign")
    with pytest.raises(RuntimeError, match="legacy SPOT"):
        c.choose(base)
    _, selected = spot("probe", release=str(release), revision=revision, sources=sources)
    assert c.choose(base) == selected
    c.validate_training(training(base, selected, c.source_plan(base)))


def test_dual_blocked_still_waits_for_registered_repair(probes):
    base, _, _ = probes
    for arm in c.LAYOUTS:
        write(base / arm / "guardian/state.json", dict(status="BLOCKED"))
    with patch.object(manager, "prepare") as prepare:
        assert manager.flex_cycle(base, base / "log")[0] == "BLOCKED"
        write(base / c.REPAIR / "single_probe/guardian/state.json", dict(status="OPEN"))
        assert manager.flex_cycle(base, base / "log")[0] == "DIAGNOSTICS"
        prepare.assert_not_called()
