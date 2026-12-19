import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from d3_mopd.curriculum import digest as state_digest
from d4_mopd import DOMAINS, checkpoints
from d4_mopd.spec import load_spec
from d4_teachers.common import digest, read, write
from direct_verl import campaign, plan, receipts

VERL = Path(os.environ.get("D4_MOPD_VERL_SRC",Path(__file__).resolve().parents[3]/"upstream_verl"))
sys.path.append(str(VERL))


@pytest.mark.parametrize("arm", ["probe", "a", "b"])
def test_production_recipe(arm, tmp_path):
    from direct_verl.trainer import Trainer
    from d4_mopd.preflight import validate_native_config
    from direct_verl.engine import install_worker
    from verl.trainer.ppo.ray_trainer import Role
    plan.pins(VERL)
    m = dict(spec=load_spec(), verl_src=str(VERL), max_prompt_tokens=4096,
             data={s: [str(tmp_path / (s+".parquet"))] for s in ("train","validation","test")},
             student={"path":"student"}, teachers={d:{"path":d} for d in DOMAINS},
             manifest_path=str(tmp_path/"manifest.json"), identity="vanilla")
    runner = SimpleNamespace(role_worker_mapping={Role.ActorRollout:object()})
    install_worker(runner)
    assert hasattr(runner.role_worker_mapping[Role.ActorRollout], "remote")
    for start,limit in ([(0,2)] if arm == "probe" else [(0,4),(4,8),(8,200),(8,8),(200,200)]):
        req = dict(start=start,limit=limit,root=str(tmp_path),folder=str(tmp_path/"attempts/x"),
                   identity="new",upstream="reference",sampler_identity="sampler", arm=arm,
                   tau=None if arm == "probe" else 1e-7)
        c = plan.compose(m,req)
        assert c.mopd.identity == "new" and c.mopd.arm == "direct_" + arm and not c.mopd.qualification
        assert c.trainer.save_freq == (-1 if arm=="probe" else 4 if limit <= 8 else 5)
        assert c.trainer.test_freq == (-1 if arm=="probe" else 10)
        assert c.trainer.total_training_steps == 200 and c.trainer.val_before_train == (arm!="probe")
        assert c.mopd.direct_tau == (1e-7 if arm=="a" else 0.0)
        assert c.actor_rollout_ref.rollout.checkpoint_engine.engine_kwargs.nccl.multi_sender is False
        assert c.data.train_batch_size == 2048 and c.data.dataloader_num_workers == 0
        assert validate_native_config(c)["optimizer_updates_per_rollout_batch"] == 1


def example(folder, arm="probe", step=1):
    uniform = dict.fromkeys(DOMAINS,.25)
    counts = dict(zip(DOMAINS,[512]*4 if step==1 else [939,475,369,265]))
    rows = [dict(sample_id=d+str(i), uid=d+str(i), domain=d, step=step) for d in DOMAINS for i in range(counts[d])]
    summary = dict(status="PASS",rows=2048,records_sha256=digest(rows),step=step,domain_means=uniform)
    write(folder/f"influence_verifier/step_{step}/scores.json",dict(records=rows,summary=summary))
    vals=dict.fromkeys(DOMAINS,0.0)
    obs=dict(kl=vals, counts=counts, ratios=uniform, jittered_ratios=uniform, next_ratios=uniform,
             diagnostic=dict(probe_fixed=arm=="probe",tau=1.e-7 if arm=="a" else 0,updated=arm!="b"),
             influence=vals,step=step,ordered_ids="ids")
    primed = arm=="probe" and step==1
    record = dict(identity=arm,step=step,curriculum=obs,optimizer_updates_per_rollout_batch=1,
                  sample_ids_sha256=digest(sorted(r["sample_id"] for r in rows)),
                  verifier=summary, direct=dict(status="PRIMED" if primed else "PASS",
                  influence=None if primed else vals,probe_tau=1.e-7 if arm=="probe" and step==2 else None))
    write(folder/f"update_{step}.json",record)
    return record


def test_probe_has_no_train_state(tmp_path):
    folder = tmp_path/"attempts/probe"
    req=dict(arm="probe",root=str(tmp_path),folder=str(folder),identity="probe",start=0,limit=2)
    events=[dict(event="VERIFIED",stage="joint_placement")]
    for step in (0,1,2):
        write(folder/f"sync_{step}.json",dict(status="PASS",identity="probe",step=step))
        events.append(dict(stage="joint_versions",event="VERIFIED",step=step,versions=[[i,step] for i in range(4)]))
        if step:
            events.append(dict(stage="joint_dispatch",validation=False,step=step,event="VERIFIED",
                               weight_step=step-1,prompts_by_replica=[512]*4))
            example(folder,step=step)
    (folder/"phase_events.jsonl").write_text("".join(json.dumps(e)+"\n" for e in events))
    write(folder/"driver_done.json",dict(identity="probe",step=2,start=0))
    write(folder/"resume.json",dict(identity="probe",step=0,model_optimizer_scheduler_rng_and_loader=False))
    write(folder/"curriculum_resume.json",dict(identity="probe",step=0))
    result=dict(identity="probe",status="PASS",step=2,tau=1e-7,
                physical_gpu_memory=dict(nodes=[dict(devices=list(range(8)))]*2))
    write(folder/"result.json",result)
    receipts.verify_pass(req)
    write(folder/"result.json",dict(result,tau=2e-7))
    with pytest.raises(RuntimeError, match="Invalid probe"):
        receipts.verify_pass(req)
    (tmp_path/"checkpoints/global_step_2").mkdir(parents=True)
    with pytest.raises(RuntimeError, match="Diagnostic produced"):
        receipts.latest(tmp_path,req)


@pytest.mark.parametrize("arm",["a","b"])
def test_verify_update_and_corruption(arm,tmp_path):
    req=dict(arm=arm,root=str(tmp_path),identity=arm,tau=1e-7)
    write(tmp_path/"cpu_preflight.json",dict(replay=dict(ordered_draws=["ids"])))
    record=example(tmp_path,arm=arm)
    assert receipts.check_update(tmp_path,req,1,None)==dict.fromkeys(DOMAINS,.25)
    with pytest.raises(RuntimeError,match="effective curriculum"):
        receipts.check_update(tmp_path,req,1,{})
    record["curriculum"]["diagnostic"]["updated"]=arm!="a"
    write(tmp_path/"update_1.json",record)
    with pytest.raises(RuntimeError):
        receipts.check_update(tmp_path,req,1,None)
    record=example(tmp_path,arm=arm)
    record["curriculum"]["influence"]["math"]=float("nan")
    write(tmp_path/"update_1.json",record)
    with pytest.raises(RuntimeError,match="Invalid Direct"):
        receipts.check_update(tmp_path,req,1,None)


def test_reject_cross_branch_or_partial_checkpoint(tmp_path):
    folder = tmp_path/"checkpoints/global_step_4"
    write(folder/"actor/ckpt_contents.json",dict(framework="megatron",global_step=4,world_size=8,
          contents={k:dict(path="state") for k in ["model","optimizer","lr_scheduler","rng_state"]}))
    for f in ["data.pt","driver.pt","actor/state"]:
        (folder/f).write_bytes(b"state")
    state=dict(identity="sampler",cursor=8192,ratios=dict.fromkeys(DOMAINS,.25),
               history=[dict(influence=dict.fromkeys(DOMAINS,1.e-6))]*4)
    snap=dict(identity="sampler",cursor=8192,sha256=state_digest(state),state_json=json.dumps(state))
    write(folder/"direct.json",dict(identity="a",sampler=snap,loaded_step=0,step=4,source_attempt="first"))
    req=dict(identity="a",arm="a",sampler_identity="sampler")
    checkpoints.commit(folder,"a","direct_a",4,"sampler")
    assert receipts.latest(tmp_path,req)==4
    with pytest.raises(RuntimeError):
        receipts.latest(tmp_path,dict(req,arm="b"))
    (folder/"data.pt").write_bytes(b"changed")
    with pytest.raises(RuntimeError):
        receipts.latest(tmp_path,req)


@pytest.mark.parametrize("state", ["BLOCKED","READY","DONE"])
def test_server_handoff_never_promotes_a_failed_probe(tmp_path,monkeypatch,state):
    calls=[]
    class G:
        def __init__(self,root):
            self.root=root
            self.plan_sha="plan"
            self.plan=dict(identity="probe",arm=root.name,tau=1,probe_result_sha="x")
        def verify(self):
            return None
        def load(self):
            return dict(status=state if self.root.name=="probe" else "READY")
    monkeypatch.setattr(campaign,"Guardian",G)
    monkeypatch.setattr(campaign,"probe_binding",lambda root:dict(tau=1,probe_result_sha="x"))
    monkeypatch.setattr(campaign,"prepare_arm",lambda g,arm,log:calls.append("prepare "+arm))
    monkeypatch.setattr(campaign,"spawn",lambda g,log:calls.append("spawn "+g.root.name))
    monkeypatch.setattr(campaign.time,"sleep",lambda _: (tmp_path/"STOP").touch())
    campaign.run(tmp_path,"probe")
    assert calls=={"BLOCKED":[],"READY":["spawn probe"],"DONE":["prepare a","spawn a","prepare b","spawn b"]}[state]
