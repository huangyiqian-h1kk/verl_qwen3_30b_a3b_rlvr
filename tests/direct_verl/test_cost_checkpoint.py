"""Native private cost checkpoints, schedule replay, ownership and cleanup."""
from contextlib import nullcontext
from itertools import islice
from pathlib import Path
from types import SimpleNamespace as Obj

import pytest
from d3_mopd import pbs
from d4_mopd.spec import load_spec
from d4_teachers.common import read, write, file_sha
from direct_verl import cost_checkpoint as cc, cost_sampler as cs, cost_topology

from test_cost_sampler import rows, replay_csv, UPSTREAM


def draw_step(plan, step):
    idx = list(islice(iter(plan.sampler), cs.BATCH))
    return plan.bind(step, [plan.ids[i] for i in idx], [plan.domains[i] for i in idx])


@pytest.mark.parametrize("case", ("vanilla", "single", "dual", "d3"))
def test_replay_both_clocks_pre_lookahead(case, rows, replay_csv, monkeypatch):
    monkeypatch.setattr(cs, "HISTORY_SHA", file_sha(replay_csv))
    def fresh():
        return cs.CostSampler(rows, load_spec(), UPSTREAM, replay_csv, case)
    first, resumed = fresh(), fresh()
    until = 172 if case in cs.PROBES else 175
    receipts = []
    for step in range(171, until + 1):
        draw_step(first, step)
        kl = None if case == "vanilla" else dict.fromkeys(cs.DOMAINS, step / 1e5)
        receipts.append(dict(step=step, case=case, curriculum=first.commit(step, kl)))
    resumed.recover(receipts, until)
    assert resumed.sampler.state_dict() == first.sampler.state_dict()
    assert draw_step(first, until+1) == draw_step(resumed, until+1)
    if case in cs.PROBES:
        assert first.d3.pending_ids == resumed.d3.pending_ids
    receipts[-1]["curriculum"]["draw"]["ordered_ids"] = "changed"
    with pytest.raises(RuntimeError, match="recovery batch"):
        fresh().recover(receipts, until)


def native_actor(path, remote, step, max_ckpt_to_keep):
    actor = Path(path)
    actor.mkdir()
    (actor / "rank").write_text("model")
    write(actor / "ckpt_contents.json", dict(framework="megatron", global_step=step, world_size=8,
          contents={k:dict(path="rank") for k in ("model", "optimizer", "lr_scheduler", "rng_state")}))


@pytest.fixture
def stage(tmp_path, rows, monkeypatch):
    revision = "a"*40
    root = tmp_path.resolve() / "diagnostics" / ("verl_cost_" + revision) / "vanilla"
    folder = root / "attempts" / ("1" * 32)
    folder.mkdir(parents=True)
    req = dict(folder=str(folder), root=str(root), revision=revision, queue="reserved", start=170,
               limit=180, identity="bench", cost_method="native", cost_case="vanilla",
               cost_checkpoint=str(tmp_path / "mix"), cost_marker="Mix170")
    write(folder / "request.json", req)
    def make():
        return cs.CostSampler(rows, load_spec(), None, None, "vanilla")
    plan = make()
    trainer = Obj(folder=folder, plan=plan, config=Obj(
        mopd=Obj(segment_start=170,identity="bench"),
        actor_rollout_ref=Obj(actor=Obj(checkpoint={}))),
        train_dataloader=Obj(state_dict=lambda:plan.sampler.state_dict()),
        actor_rollout_wg=Obj(save_checkpoint=native_actor))
    monkeypatch.setattr("d4_mopd.phase_runtime.assert_training_ready",lambda t:None)
    monkeypatch.setattr(pbs.PBS,"storage",lambda client:dict(headroom=cc.SAVE_MIN))
    monkeypatch.setattr(cost_topology, "verify_trace", lambda req, end_step:{"updates": end_step-170})
    active = draw_step(plan, 171)
    for step in range(171, 176):
        write(folder/f"update_{step}.json", dict(case="vanilla",step=step,curriculum=plan.commit(step,None)))
        write(folder/f"sync_{step}.json", dict(step=step))
        if step == 175:
            path = cc.stage(trainer,step)
        active = draw_step(plan, step+1)
        write(folder/f"cost_step_{step}.json", dict(step=step,next_draw=active))
    assert not cc.latest(req)
    return trainer, req, path, make, active


def test_publish_then_restore_and_cleanup(stage):
    trainer, req, path, make, draw = stage
    f = trainer.folder
    rec = cc.publish(f, 175, draw)
    assert cc.latest(req) == rec
    cc.cleanup_partial(req)
    assert path.exists()
    resumed = f.with_name("2"*32)
    resumed.mkdir()
    write(resumed / "request.json", dict(req,queue="spot",folder=str(resumed)))
    plan = make()
    saved, windows = cc.prefix(resumed, plan, 175, str(f))
    assert saved == rec and len(windows) == 5 and draw_step(plan,176) == draw
    assert (resumed/"sync_174.json").is_file() and not (resumed/"sync_175.json").exists()
    root = f.parent.parent
    with pytest.raises(FileNotFoundError):
        cc.cleanup(req)
    write(resumed / "accepted.json", dict(status="PASS"))
    write(root / "pass.json",dict(state="F",exit="0",attempt=resumed.name,accepted=file_sha(resumed/"accepted.json")))
    with pbs.lock(root / "writer.lock"), pytest.raises(BlockingIOError):
        cc.cleanup(req)
    cc.cleanup(req)
    assert not path.exists() and cc.latest(req) is None
    assert (f/"update_175.json").exists() and (f/"recovery_175.json").exists()


def test_torn_save_and_insufficient_capacity(stage,monkeypatch):
    trainer, req, path, _, draw = stage
    monkeypatch.setattr(cost_topology,"verify_trace",lambda *a,**kw: (_ for _ in ()).throw(RuntimeError("trace")))
    with pytest.raises(RuntimeError,match="trace"):
        cc.publish(trainer.folder,175,draw)
    assert not cc.latest(req)
    cc.cleanup_partial(req)
    assert not path.exists()
    trainer.plan.pending=None
    monkeypatch.setattr(pbs.PBS, "storage", lambda client:dict(headroom=cc.SAVE_MIN-1))
    assert cc.stage(trainer,175) is None
    assert not path.exists()


def test_reject_changed_receipts_and_foreign_paths(stage):
    trainer, req, path, _, draw = stage
    f = trainer.folder
    cc.publish(f, 175, draw)
    with pytest.raises(RuntimeError):
        cc.latest(dict(req,identity="foreign"))
    with pytest.raises(RuntimeError):
        cc.latest(dict(req,root=str(f)))
    write(f/"sync_171.json",dict(step=175))
    with pytest.raises(RuntimeError,match="Changed private recovery receipt"):
        cc.latest(req)
