import asyncio
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from d4_mopd.spec import load_spec
from d4_mopd import DOMAINS, checkpoints
from d4_teachers.common import read, write
from d3_mopd.curriculum import digest as sampler_digest
from d3_verl import weight_sync, runtime
from d3_verl.plan import compose, ARM

VERL = Path(os.environ.get("D4_MOPD_VERL_SRC",Path(__file__).resolve().parents[3]/"upstream_verl"))
sys.path.append(str(VERL))


def test_config_preserves_formal_horizon(tmp_path):
    from d3_verl.trainer import Trainer
    from d4_mopd.preflight import validate_native_config
    m = dict(spec=load_spec(), verl_src=str(VERL), max_prompt_tokens=4096,
             data={s: [str(tmp_path / (s+".parquet"))] for s in ("train","validation","test")},
             student={"path":"student"}, teachers={d:{"path":d} for d in DOMAINS},
             manifest_path=str(tmp_path/"manifest.json"), identity="vanilla")
    for start,limit in [(0,4),(4,8),(8,200),(8,8),(200,200)]:
        req = dict(start=start,limit=limit,root=str(tmp_path),folder=str(tmp_path/"attempts/x"),
                   identity="new",upstream="d3",sampler_identity="sampler")
        c = compose(m,req)
        assert c.mopd.identity == "new" and c.mopd.arm == ARM and not c.mopd.qualification
        assert c.trainer.save_freq == (4 if limit <= 8 else 5)
        assert c.trainer.test_freq == 10 and c.trainer.total_training_steps == 200
        assert c.actor_rollout_ref.rollout.checkpoint_engine.engine_kwargs.nccl.multi_sender is False
        assert c.data.train_batch_size == 2048 and c.data.dataloader_num_workers == 0
        assert validate_native_config(c)["optimizer_updates_per_rollout_batch"] == 1


@pytest.mark.parametrize("fail", [False,True])
def test_transport_order(monkeypatch, fail):
    events = []
    async def note(label):
        events.append(label)
        if label == "recv" and fail:
            raise RuntimeError("test receiver")
    class Actor:
        world_size = 8
        def update_weights(self,global_steps,mode):
            assert global_steps==4
            return [note(mode)]
        def execute_checkpoint_engine(self,methods):
            assert methods == ["finalize"]*8
            return [note("free")]
    class Group(Actor):
        def update_weights(self,global_steps):
            assert global_steps==4
            return [note("recv")]
    monkeypatch.setattr(weight_sync,"_remote_group",lambda handles:Group())
    reps = [NS(workers=[object() for j in range(4)],wake_up=lambda:note("wake")) for i in range(4)]
    manager = NS(backend="nccl",replicas=reps,actor_wg=Actor(),build_process_group=lambda g:events.append("init"))
    if fail:
        with pytest.raises(RuntimeError,match="receiver"):
            asyncio.run(weight_sync.sync_replicas(manager,4))
        assert "naive" not in events
    else:
        asyncio.run(weight_sync.sync_replicas(manager,4))
        assert events == ["wake","wake","init","nccl","recv","free","free","naive"]


def fake_checkpoint(root, start, step, name):
    path = root/"checkpoints"/f"global_step_{step}"
    write(path/"actor/ckpt_contents.json",dict(framework="megatron",global_step=step,world_size=8,
          contents={k:dict(path="state") for k in ["model","optimizer","lr_scheduler","rng_state"]}))
    for file in ["data.pt","driver.pt","actor/state"]:
        (path/file).write_bytes(b"state")
    state = dict(identity="sampler",cursor=2048*step,history=[{}]*step)
    snapshot = dict(identity="sampler",cursor=2048*step,sha256=sampler_digest(state),state_json=json.dumps(state))
    write(path/"d3.json",dict(identity="run",step=step,loaded_step=start,source_attempt=name,sampler=snapshot))
    checkpoints.commit(path,"run",ARM,step,"sampler",resumed_from=start)
    return snapshot


def test_both_native_boundaries_and_corruption(tmp_path):
    p = dict(identity="run",sampler_identity="sampler")
    assert runtime.latest(tmp_path,p)==0
    fake_checkpoint(tmp_path,0,4,"first")
    assert runtime.latest(tmp_path,p)==4
    fake_checkpoint(tmp_path,4,8,"second")
    assert runtime.latest(tmp_path,p)==8
    with pytest.raises(RuntimeError):
        runtime.latest(tmp_path,dict(p,identity="other"))
    (tmp_path/"checkpoints/global_step_8/d3.json").write_text("{}")
    with pytest.raises(RuntimeError):
        runtime.latest(tmp_path,p)


def test_qualification_restart_and_incomplete_last_sync(tmp_path):
    identity = "run"
    events = [dict(stage="joint_placement")]
    for step in range(5):
        if step:
            events.append(dict(stage="joint_dispatch",step=step,weight_step=step-1,
                               validation=False,prompts_by_replica=[512]*4))
            write(tmp_path/f"update_{step}.json",dict(identity=identity,step=step,
                  optimizer_updates_per_rollout_batch=1,curriculum=dict(step=step,
                  kl={k:0.1 for k in DOMAINS}, counts={k:512 for k in DOMAINS})))
        if step<4:
            events.append(dict(stage="joint_versions",step=step,versions=[[i,step] for i in range(4)]))
            write(tmp_path/f"sync_{step}.json",dict(status="PASS",identity=identity,step=step))
    path = tmp_path/"phase_events.jsonl"
    path.write_text("".join(json.dumps(dict(e,event="VERIFIED"))+"\n" for e in events))
    runtime.verify_trace(tmp_path,identity,0,4,sync_end=3)
    with pytest.raises(RuntimeError):
        runtime.verify_trace(tmp_path,identity,0,4)
    events[-1]["prompts_by_replica"] = [1024,1024,0,0]
    path.write_text("".join(json.dumps(dict(e,event="VERIFIED"))+"\n" for e in events))
    with pytest.raises(RuntimeError):
        runtime.verify_trace(tmp_path,identity,0,4,sync_end=3)
