"""Exercise the cross-release handoff without launching any workers."""
from concurrent.futures import ThreadPoolExecutor

import pytest

from d3_mopd.pbs import read, sha, write
from d4_teachers.common import digest
from direct_verl import calibration as c, control_worker as worker, plan, receipts


@pytest.fixture
def campaign(tmp_path, monkeypatch):
    base = tmp_path.resolve() / "campaigns" / "direct"
    manifest = dict(python="/python", verl_src="/verl", manifest_path=str(tmp_path / "manifest.json"),
                    data_summary={"train": {"sha256": "train"}, "validation": {"sha256": "valid"}})
    manifest["identity"] = digest(manifest)
    write(manifest["manifest_path"], manifest)
    monkeypatch.setattr(plan.joint, "MANIFEST_ID", manifest["identity"])
    monkeypatch.setattr(plan, "pins", lambda src: {"test": "pinned"})
    # The separate native trace tests cover the full 2x2048 verifier inventory.
    # Exercise the real terminal chain, PBS rendering, classify and verify_pass.
    monkeypatch.setattr(receipts, "verify_trace", lambda folder, req: None)

    def diagnostic(arm="single_probe", tau=1e-5, utc="2026-12-20T08:00:00+00:00", **changes):
        revision, sources = next(iter(c.PROBE_RELEASES.items()))
        release = tmp_path.resolve() / "releases" / revision
        write(release / "RELEASE_SHA", revision)
        root = base / arm
        folder = root / "attempts" / "one"
        p = dict(arm=arm, root=str(root), revision=revision, release=str(release), sources=sources,
                 schema=plan.schema(arm), reserve_bytes=plan.RESERVE[arm], tau=None, probe_result_sha=None,
                 manifest=manifest["manifest_path"], manifest_sha=sha(manifest["manifest_path"]),
                 manifest_id=manifest["identity"], upstream="/upstream", peer_root="/peer",
                 python="/python", verl_src="/verl", sampler_identity="probe-sampler", **plan.roots(base, arm))
        p.update(changes)
        p["identity"] = identity = digest(p)
        write(root / "plan.json", p)
        write(root / "agent.yaml", plan.joint.AGENT)
        write(root / "cpu_preflight.json", dict(status="PASS", identity=identity, pins={"test": "pinned"},
              reward=dict(status="PASS"), replay=dict(status="PASS", sampler_identity=p["sampler_identity"],
              arm="probe", steps=2, training_rows=40000, validation_rows=1024)))
        ps = sha(root / "plan.json")
        name = worker.NAMES[arm]["probe"]
        req = dict(p, stage="probe", start=0, limit=2, folder=str(folder), job_name=name, queue="reserved",
                   nodes=c.LAYOUTS[arm], hours=worker.hours_for_arm(arm), plan_sha=ps)
        write(folder / "request.json", req)
        write(folder / "stage.pbs", worker.render(req))
        job = dict(folder=str(folder), name=name, id="123.pbs1", queue="reserved",
                   request_sha=sha(folder / "request.json"), script_sha=sha(folder / "stage.pbs"))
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

    return base, diagnostic


def test_pending_and_legacy_are_read_only(campaign):
    base, diagnostic = campaign
    assert c.binding(base / "probe") is None
    assert c.eligible(base) == set()
    assert c.choose(base) is None
    diagnostic()
    write(base / "single_probe/guardian/state.json", dict(status="OPEN"))
    assert c.choose(base) is None
    assert not (base / c.FILE).exists()


@pytest.mark.parametrize("first,second", [("single_probe", "probe"), ("probe", "single_probe")])
def test_arrival_order_does_not_change_scale(campaign, first, second):
    base, diagnostic = campaign
    _, selected = diagnostic(first)
    assert c.eligible(base) == {c.LAYOUTS[first]}
    with ThreadPoolExecutor(max_workers=3) as pool:
        assert list(pool.map(c.choose, [base]*3)) == [selected]*3
    marker = base / c.FILE
    original = marker.read_bytes(), marker.stat().st_ino
    diagnostic(second, tau=2e-5, utc="2026-12-20T07:59:59+00:00")
    assert c.eligible(base) == {1, 2}
    assert c.choose(base) == c.binding(base / "probe") == c.binding(base / "single_probe") == selected
    assert (marker.read_bytes(), marker.stat().st_ino) == original
    approved = read(base / first / "plan.json")
    for arm in ("a", "b"):
        training = dict(arm=arm, root=str(base / arm), release="/next/release", schema=plan.schema(arm),
                        **selected, **plan.roots(base, arm), **{k: approved[k] for k in c.COMMON})
        c.validate_training(training)
        for key in (*c.COMMON, "tau", "probe_result_sha", "probe_root", "single_probe_root"):
            with pytest.raises(RuntimeError):
                c.validate_training({**training, key: "foreign"})


def test_terminal_utc_breaks_tie_when_both_visible(campaign):
    base, diagnostic = campaign
    diagnostic()
    _, selected = diagnostic("probe", tau=2e-5, utc="2026-12-20T16:59:59+09:00")
    assert c.choose(base) == selected


@pytest.mark.parametrize("key", ["upstream", "peer_root", "sampler_identity"])
def test_incompatible_layouts(campaign, key):
    base, diagnostic = campaign
    diagnostic()
    diagnostic("probe", **{key: "foreign"})
    with pytest.raises(RuntimeError, match="different inputs"):
        c.choose(base)
    assert not (base / c.FILE).exists()


@pytest.mark.parametrize("key", ["revision", "sources", "single_probe_root", "manifest_sha"])
def test_changed_reviewed_inputs(campaign, key):
    base, diagnostic = campaign
    diagnostic(**{key: "foreign"})
    with pytest.raises(RuntimeError):
        c.choose(base)


@pytest.mark.parametrize("file", ["request.json", "stage.pbs", "result.json", "owner.json",
                                  "outcome.json", "terminal.json", "update_2.json"])
def test_damaged_selected_evidence_cannot_switch_to_another_probe(campaign, file):
    base, diagnostic = campaign
    folder, selected = diagnostic()
    assert c.choose(base) == selected
    diagnostic("probe", tau=2e-5)
    path = folder / file
    if file == "stage.pbs":
        write(path, "changed")
    else:
        write(path, dict(read(path), id="other", direct={"probe_tau": 1.0}))
    with pytest.raises(RuntimeError):
        c.choose(base)
    with pytest.raises(RuntimeError):
        c.binding(base / "probe")
    assert read(base / c.FILE)["tau"] == selected["tau"]


def test_invalid_scale_and_frozen_record(campaign):
    base, diagnostic = campaign
    diagnostic(tau=0.0)
    with pytest.raises(RuntimeError):
        c.choose(base)
    diagnostic()
    c.choose(base)
    write(base / c.FILE, dict(read(base / c.FILE), tau=9.0))
    with pytest.raises(RuntimeError):
        c.eligible(base)
    with pytest.raises(RuntimeError):
        c.choose(base)


def test_symlink_escape_rejected(campaign):
    base, diagnostic = campaign
    diagnostic()
    moved = base.parent / "other"
    (base / "single_probe").rename(moved)
    (base / "single_probe").symlink_to(moved, target_is_directory=True)
    with pytest.raises(RuntimeError):
        c.choose(base)
