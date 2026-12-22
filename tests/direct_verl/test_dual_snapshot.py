"""Private Direct B restore inputs with the authentic native receipt format."""
import json
from pathlib import Path
import shutil
from types import SimpleNamespace

import pytest

from d3_mopd.curriculum import digest as state_sha
from d4_mopd import DOMAINS, checkpoints
from d4_teachers.common import digest, file_sha, read, write
from direct_verl import dual_snapshot as snap, plan, scale_topology, val_execution


@pytest.fixture
def tree(tmp_path, monkeypatch):
    base = tmp_path.resolve()
    release = base / "releases" / ("c" * 40)
    release.mkdir(parents=True)
    (release / "RELEASE_SHA").write_text(release.name)
    monkeypatch.setattr(plan, "RELEASE", release)
    root = base / "diagnostics" / ("dual_recovery_" + release.name) / "b"
    src = base / "campaigns" / ("direct_three_spot_" + val_execution.SOURCE) / "b"
    p = dict(root=str(src), revision=val_execution.SOURCE, arm="b", sampler_identity="sampler")
    p["identity"] = digest(p)
    write(src / "plan.json", p)
    monkeypatch.setitem(val_execution.PLAN_SHA, "b", file_sha(src / "plan.json"))
    write(src / "cpu_preflight.json", dict(status="PASS", identity=p["identity"],
                                           replay=dict(sampler_identity=p["sampler_identity"])))
    (src / "agent.yaml").write_text(plan.joint.AGENT)
    cursor = 2048 * 50
    last = dict(influence=dict.fromkeys(DOMAINS, 0.1), ordered_ids="draw")
    state = dict(identity="sampler", cursor=cursor, history=[last] * 50, ratios=dict.fromkeys(DOMAINS, 0.25))
    sampler = dict(identity="sampler", cursor=cursor, state_json=json.dumps(state), sha256=state_sha(state))
    cp = src / snap.CP
    write(cp / "direct.json", dict(sampler=sampler, identity=p["identity"], step=50,
                                   loaded_step=45, source_attempt="old"))
    for f in ("data.pt", "driver.pt"):
        (cp / f).write_bytes(f.encode())
    keys = ("model", "optimizer", "lr_scheduler", "rng_state")
    write(cp / "actor/ckpt_contents.json", dict(framework="megatron", global_step=50, world_size=8,
                                               contents={k: dict(path=k) for k in keys}))
    for k in keys:
        (cp / "actor" / k).write_bytes(k.encode())
    checkpoints.commit(cp, p["identity"], "direct_b", 50, "sampler", resumed_from=45)
    write(src / "attempts/old/update_50.json", dict(step=50, identity=p["identity"],
        curriculum=dict(step=50, next_ratios=state["ratios"], **last),
        domains={d: dict(prompts=512, response_tokens=512*600) for d in DOMAINS}))
    write(src / "validation/step_50.json", {"cached": True})
    write(src / "guardian/state.json", {"state": "live"})
    req = dict(p, root=str(root), start=50, nodes=2, queue="reserved", dual_recovery=True)
    return src, root, req


def test_pinned_restore_is_independent_after_production_retention(tree):
    src, root, req = tree
    before = checkpoints.inventory(src / snap.CP)
    root.mkdir(parents=True)
    receipt = snap.prepare(src, root)
    assert receipt["hardlinks"] == len(before) + 1 and receipt["checkpoint_bytes_copied"] == 0
    assert checkpoints.inventory(src / snap.CP) == before
    for name in before:
        assert (root / snap.CP / name).samefile(src / snap.CP / name)
    for name in ("agent.yaml", "cpu_preflight.json", "attempts/old/update_50.json"):
        assert not (root / name).samefile(src / name)
        assert file_sha(root / name) == file_sha(src / name)
    for name in ("guardian", "validation", "plan.json"):
        assert not (root / name).exists()
    assert read(root / "source_plan.json") == read(src / "plan.json")
    shutil.rmtree(src / snap.CP)
    write(src / "attempts/old/update_50.json", {"updated": True})
    write(root / "attempts/new/update_51.json", {"step": 51})
    write(root / "validation/step_50.json", {"cached": False})
    assert read(src / "validation/step_50.json") == {"cached": True}
    assert snap.verify(root, req) == receipt
    c = SimpleNamespace(run_dir=str(root), segment_start=50, identity=req["identity"])
    assert scale_topology._resume_means(c) == dict.fromkeys(DOMAINS, 600)


def test_interrupted_pin_does_not_publish_or_copy(tree, monkeypatch):
    src, root, _ = tree
    cp = src / snap.CP
    before = checkpoints.inventory(cp)
    link = snap.os.link
    def fail_link(a, b, **kwargs):
        if Path(a).name == "driver.pt":
            raise OSError("no hard links")
        link(a, b, **kwargs)
    monkeypatch.setattr(snap.os, "link", fail_link)
    with pytest.raises(OSError, match="no hard links"):
        snap.prepare(src, root)
    assert not root.exists() and not list(root.parent.glob(".pin_b50_*"))
    assert checkpoints.inventory(cp) == before
    assert all((cp / name).stat().st_nlink == 1 for name in before)


@pytest.mark.parametrize("field", ["arm", "start", "root", "identity", "sampler_identity", "queue", "nodes",
                                    "dual_recovery"])
def test_bound_request(tree, field):
    src, root, req = tree
    snap.prepare(src, root)
    with pytest.raises(RuntimeError, match="Request does not match"):
        snap.verify(root, {**req, field: "wrong"})


def test_source_and_destination_are_fenced(tree):
    src, root, _ = tree
    for source, dest in ((src, src), (src.with_name("a"), root), (src, root.with_name("a"))):
        with pytest.raises(RuntimeError):
            snap.prepare(source, dest)
    root.parent.mkdir(parents=True)
    root.symlink_to(src)
    with pytest.raises(RuntimeError):
        snap.prepare(src, root)
    assert not (src / snap.RECEIPT).exists()


def test_refuses_prior_output_and_changed_private_metadata(tree):
    src, root, _ = tree
    snap.prepare(src, root)
    with pytest.raises(RuntimeError, match="Existing diagnostic"):
        snap.prepare(src, root)
    path = root / "attempts/old/update_50.json"
    write(path, dict(read(path), changed=True))
    with pytest.raises(RuntimeError, match="snapshot changed"):
        snap.verify(root)


def test_wrong_update_cannot_seed_rollout_schedule(tree):
    src, root, _ = tree
    update = src / "attempts/old/update_50.json"
    row = read(update)
    row["curriculum"]["ordered_ids"] = "foreign"
    write(update, row)
    with pytest.raises(RuntimeError, match="disagrees"):
        snap.prepare(src, root)
    assert not root.exists()
