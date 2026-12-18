"""Exercise the actual shadow ledger, run selection, and teacher port exception."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from d3_mopd import checkpoint as ck, pbs, plan, supervise, t4_snapshot
from d3_mopd.curriculum import digest


# Adopted r1 and r4 identities under d3_200roll_v1.
IDENTITIES = {
    1: "404bb94d7b78863cd1a8e4afcccbc2fca681c322bcbbcfff330fa971fb0a16f8",
    4: "aaee7f4c37ca4be0e6278d5b45c1606a3d2d22dae486cfca1a120ef0cdb12b85",
}


@pytest.fixture
def setup_plan(tmp_path, monkeypatch):
    def build(r=1, *, nodes=2, start=7, trial=False, challenge=True, legacy=None):
        root = tmp_path.resolve()
        arm = f"r{r}"
        run = root / "runs" / arm
        folder = root / "pairs" / arm / "pair" / "reserved"
        attempt = folder / "trial" if trial else folder
        release = Path(plan.__file__).resolve().parents[1]
        assets = dict(identity="1004bfef3dc2916ac57860bb92a3f5114cac88795ddbb39f852717cf739228a6")
        pbs.write(root / "assets/assets.json", assets)
        recorded = plan.recipe(assets, arm, r, release)
        if legacy is None:
            legacy = r == 1
        if legacy:
            recorded["files"][supervise.TEACHER_FILE] = supervise.ORIGINAL_PORTS_SHA
        binding = dict(identity=digest(recorded), responses=r)
        pbs.write(run / "recipe.json", recorded)
        save = run / "checkpoints/old"
        ck.begin(run, save, **binding)
        i = start - 1
        pbs.write(save / ck.TRACKER, str(i))
        pbs.write(save / ck._native(i) / "shard.distcp", "weights")
        pbs.write(save / ck._sampler(i), "sampler")
        sampler = dict(sampler_recipe="recipe", sampler_history="history")
        with patch.object(ck, "_check_native"), patch.object(ck, "_check_sampler", return_value=sampler):
            original = ck.seal(run, save, i, **binding)
        adoption = root / "guardian/adoptions" / (arm + ".json")
        pbs.write(adoption, dict(identity=binding["identity"], checkpoint_identity=original["checkpoint_identity"]))
        request = dict(spec=dict(nodes=nodes, hours=24, task=arm),
                       job=dict(challenge=challenge, folder=str(folder), queue="reserved"))
        owner = dict(id="123.pbs1", task=arm, generation="new", folder=str(folder),
                     queue="reserved", **pbs.stamp())
        pbs.write(folder.parent / "owner.json", owner)
        pbs.write(folder / "owner.json", owner)
        pbs.write(folder / "request.json", request)
        if trial:
            pbs.write(attempt / "owner.json", owner)
            pbs.write(attempt / "request.json", request)
            t4_snapshot.create_snapshot(run, attempt / "shadow", **binding)
        env = dict(D3_TASK=arm, D3_ROOT=root, D3_ATTEMPT=attempt, D3_ASSETS=root / "assets",
                   D3_RELEASE=release, PBS_JOBID=owner["id"], D3_GENERATION=owner["generation"],
                   PBS_QUEUE="R9920261000")
        for key, value in env.items():
            monkeypatch.setenv(key, str(value))
        return SimpleNamespace(run=run, attempt=attempt, adoption=adoption, binding=binding,
                               original=original, recipe=recorded, folder=folder)
    return build


@pytest.mark.parametrize("nodes,challenge", [(1, False), (2, True), (2, False)])
@pytest.mark.parametrize("r", [1, 4])
def test_formal_layout_without_rebinding(setup_plan, nodes, challenge, r):
    ctx = setup_plan(r, nodes=nodes, challenge=challenge)
    plan.create()
    data = pbs.read(ctx.attempt / "plan.json")
    assert data["layout"] == ("T1" if nodes == 1 else "T4")
    assert data["limit"] == 200 and data["start"] == 7
    assert data["identity"] == ctx.binding["identity"] == IDENTITIES[r]
    assert data["responses"] == r
    assert data["load"] == ctx.original["load"] and data["run"] == str(ctx.run)
    assert pbs.read(ctx.run / "recipe.json") == ctx.recipe


@pytest.mark.parametrize("r,start", [(1, 20), (4, 7), (4, 2), (1, 198)])
def test_trial_binds_one_new_rollout_and_never_fences_formal_writer(setup_plan, r, start):
    ctx = setup_plan(r, start=start, trial=True)
    shadow = ctx.attempt / "shadow"
    pinned = ck.recover(shadow, **ctx.binding)
    ledger = ctx.run / "checkpoints" / ck.LEDGER
    before = ledger.read_bytes()
    plan.create()
    data = pbs.read(ctx.attempt / "plan.json")
    assert data["layout"] == "T4" and data["arm"] == f"r{r}"
    assert data["start"] == start and data["limit"] == start + 1
    assert data["load"] == pinned["load"] and data["checkpoint_identity"] == pinned["checkpoint_identity"]
    assert data["run"] == str(shadow) and data["save"] == str(shadow / "checkpoints/new")
    assert data["identity"] == ctx.binding["identity"] and data["responses"] == r
    assert ledger.read_bytes() == before


@pytest.mark.parametrize("opts", [dict(nodes=1), dict(challenge=False), dict(start=199), dict(start=200)])
def test_invalid_trial_rejected_before_writer_open(setup_plan, opts):
    ctx = setup_plan(trial=True, **opts)
    with pytest.raises(pbs.Unknown):
        plan.create()
    assert not (ctx.attempt / "shadow/checkpoints/new").exists()
    assert not (ctx.run / "checkpoints/new").exists()


def test_trial_rejects_wrong_adopted_parent(setup_plan):
    ctx = setup_plan(trial=True, start=2)
    pbs.write(ctx.adoption, dict(identity=ctx.binding["identity"], checkpoint_identity="wrong"))
    with pytest.raises(pbs.Unknown, match="adoption lineage"):
        plan.create()


def test_trial_requires_snapshot_pin(setup_plan):
    ctx = setup_plan(trial=True)
    path = ctx.attempt / "shadow/checkpoints" / ck.LEDGER
    ledger = pbs.read(path)
    ledger["t4_snapshot"]["pinned"] = "wrong"
    pbs.write(path, ledger)
    with pytest.raises(pbs.Unknown, match="snapshot boundary"):
        plan.create()


def test_port_exception_only_applies_to_r1(setup_plan):
    ctx = setup_plan(4, legacy=True)
    with pytest.raises(pbs.Unknown, match="incompatible training recipe"):
        plan.create()
    assert not (ctx.run / "checkpoints/new").exists()


def test_no_other_recipe_drift(setup_plan):
    ctx = setup_plan(1)
    ctx.recipe["files"]["d3_mopd/sampler.py"] = "unexpected"
    pbs.write(ctx.run / "recipe.json", ctx.recipe)
    with pytest.raises(pbs.Unknown, match="incompatible training recipe"):
        plan.create()


def test_r4_trial_reserved_only(setup_plan, monkeypatch):
    setup_plan(4, trial=True)
    monkeypatch.setenv("PBS_QUEUE", "rt_HF")
    with pytest.raises(pbs.Unknown, match="R4 formal queue"):
        plan.create()
