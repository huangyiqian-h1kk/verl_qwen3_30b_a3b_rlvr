import sys
from types import SimpleNamespace as Obj
import json
from pathlib import Path
from unittest.mock import Mock
import pytest

from d3_mopd import training as t, teachers, plan, records, pbs

@pytest.mark.parametrize("task,expected",[
    ("11",("r1",1,"T1",2)),("14",("r4",4,"T1",2)),("31",("bench31",1,"T3",2)),
    ("41",("bench41",1,"T4",2)),("r1",("r1",1,"T1",200)),("r4",("r4",4,"T1",200))])
def test_assignment(task, expected):
    assert plan.assignment(task)==expected

def test_budget():
    assert [i for i in range(1,16) if t.policy(i,1,200)]==[3,5,10,15]
    assert all(t.policy(i,4,200) for i in range(3,18))
    assert t.policy(2,1,2) and not t.policy(1,4,2)

def test_token_guard():
    from d4_teachers.common import digest
    meta=dict(prompt_tokens=2,prompt_token_hash=digest([1,2]),generation_max_tokens=65534,sample_id="1")
    s=Obj(metadata=meta)
    assert teachers.token_check(s,[1,2],{"max_new_tokens":65536})["max_new_tokens"]==65534
    with pytest.raises(RuntimeError):teachers.token_check(s,[2,1],{})
    meta["generation_max_tokens"]+=1
    with pytest.raises(RuntimeError):teachers.token_check(s,[1,2],{})

def test_training_records(monkeypatch,tmp_path):
    monkeypatch.setenv("D3_ATTEMPT",str(tmp_path))
    for j in range(4):
        for k in range(8):
            pbs.write(records.marker(5,j,k),dict(rollout=5,step=j,rank=k,size=2048))
    records.verify(5,4)
    with pytest.raises(pbs.Unknown):records.verify(5,1)
    records.marker(5,1,2).unlink()
    with pytest.raises(pbs.Unknown):records.verify(5,4)
    pbs.write(tmp_path/"storage_start.json",dict(headroom=10**12,used=24*10**12,**pbs.stamp()))
    with pytest.raises(pbs.Unknown):t.guard_save()

@pytest.mark.parametrize("r",[1,4])
@pytest.mark.parametrize("start",[0,2])
def test_two_rollouts(monkeypatch,tmp_path,r,start):
    monkeypatch.setenv("D3_ATTEMPT",str(tmp_path))
    monkeypatch.setitem(sys.modules,"ray",Obj(get=lambda x:x))
    pbs.write(tmp_path/"plan.json",dict(task=f"1{r}",identity="id",layout="T1",responses=r,run=str(tmp_path),
              start=start,limit=2,generation="g",checkpoint_identity="ck" if start else None))
    proof=dict(next_rollout_id=2,load="from",optimizer_updates=2*r,checkpoint_identity="ck")
    monkeypatch.setattr(t.checkpoint,"recover",lambda *a,**k:proof if start else None)
    monkeypatch.setattr(t,"remaining",lambda p:3600)
    monkeypatch.setattr(t,"guard_save",lambda:None)
    monkeypatch.setattr(t,"retire_old",Mock())
    order=[]
    def seal(run,save,i,**kw):
        assert i==1 and kw=={"identity":"id","responses":r}
        order.append("seal")
        return dict(proof,bytes=100)
    monkeypatch.setattr(t.checkpoint,"seal",seal)
    monkeypatch.setattr(t.records,"verify",lambda i,v:order.append(("verified",i,v)))
    manager=Obj(generate=Obj(remote=lambda i:order.append(("generate",i))),
                save=Obj(remote=lambda i:order.append(("sampler",i))))
    actor=Obj(async_train=lambda i,data:order.append(("train",i)),
              save_model=lambda i,force_sync:order.append(("save",i,force_sync)))
    args=Obj(start_rollout_id=start,n_samples_per_prompt=r,global_batch_size=2048,num_rollout=200,
             load="from" if start else None,save="save")
    out=t.train(args,manager,actor,lambda a,m,o,n:order.append(("sync",n)))
    assert out["optimizer_updates"]==2*r and out["status"]=="PASS"
    if start==2:
        assert not order and pbs.read(tmp_path/"resume.json")["completed_rollouts"]==2
    else:
        assert order==[("generate",0),("train",0),("verified",0,r),("sync",1),
                       ("generate",1),("train",1),("verified",1,r),("save",1,True),
                       ("sampler",1),("sync",2),"seal"]
