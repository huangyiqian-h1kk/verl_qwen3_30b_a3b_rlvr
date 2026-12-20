"""Real production configs, simulated PBS and local gradient packing checks."""
from pathlib import Path
import os
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from d3_mopd.pbs import read, write, sha
from d4_mopd import DOMAINS
from d4_mopd.spec import load_spec
from direct_verl import SCALE, calibration, control, control_worker as worker, plan, queue_race as race
from direct_verl.scale_packing import regroup
from test_control_direct import PBS

VERL = Path(os.environ.get("D4_MOPD_VERL_SRC", Path(__file__).resolve().parents[3]/"upstream_verl"))
sys.path.append(str(VERL))


def test_packing():
    from tensordict import TensorDict
    codes = torch.tensor([0,1,3,0,2,1,2,3,2,3,2,0])
    data = TensorDict(dict(di_domain=codes, row=torch.arange(len(codes))), batch_size=[len(codes)])
    def prepare(data, **kwargs):
        order = [list(range(1, len(data))), [0]]
        return [data[p] for p in order], order
    batches, indices = regroup(data, prepare, lambda d, mask: d[mask])
    assert len(batches) == 8
    for b, idx in zip(batches,indices,strict=True):
        assert len(b["di_domain"].unique()) == 1
        assert b["row"].tolist() == idx
    def broken(data):
        return [data], [[0]*len(data)]
    with pytest.raises(RuntimeError):
        regroup(data, broken, lambda d,mask:d[mask])


@pytest.mark.parametrize("arm,n", SCALE.items())
def test_scale_config(arm, n, tmp_path):
    from direct_verl import scale_topology as top
    from d4_mopd.preflight import validate_native_config
    m = dict(spec=load_spec(), verl_src=str(VERL), max_prompt_tokens=4096,
             data={s: [str(tmp_path / (s+".parquet"))] for s in ("train","validation","test")},
             student={"path":"student"}, teachers={d:{"path":d} for d in DOMAINS},
             manifest_path=str(tmp_path/"manifest.json"), identity="vanilla")
    r = dict(start=0,limit=2,root=str(tmp_path/arm),folder=str(tmp_path/arm/"attempts/x"),
             identity="scale",upstream="reference",sampler_identity="sampler",arm=arm,nodes=n,tau=None)
    with top.install():
        cfg = plan.compose(m,r)
        assert top.validate_config(cfg)==n
        assert cfg.trainer.total_training_steps == 200
        assert (cfg.trainer.save_freq,cfg.trainer.test_freq)==(-1,-1)
        assert validate_native_config(cfg)["optimizer_updates_per_rollout_batch"]==1
    assert plan.layouts(arm)==(n,) and plan.binding(tmp_path/arm,arm)["tau"] is None
    for field,value in [("limit",4),("nodes",2),("tau",.1)]:
        with pytest.raises(RuntimeError):
            plan.compose(m, {**r,field:value})


@pytest.mark.parametrize("arm,n", SCALE.items())
def test_scale_race_and_isolation(tmp_path, arm, n, monkeypatch):
    base=tmp_path.resolve()/"speed_check"
    peer=tmp_path.resolve()/"peer"
    (peer/"guardian").mkdir(parents=True)
    (peer/"guardian/controller.lock").touch()
    client=PBS(base)
    client.enabled=("reserved","spot")
    monkeypatch.setattr(plan, "sources", lambda:"pinned")
    assert race.race_arms(base)==tuple(SCALE)
    assert not set(SCALE).intersection(calibration.SOURCES)
    assert not set(SCALE).intersection(calibration.LAYOUTS)
    assert race.race_arms(base.parent/"repair_v1")==("single_probe",)
    assert race.race_arms(base.parent)==("probe","single_probe")
    for shadow,queue in ((False,"reserved"),(True,"spot")):
        root=(base/"spot" if shadow else base)/arm
        p=dict.fromkeys((*calibration.COMMON,"sampler_identity"),"input")
        p.update(arm=arm,root=str(root),identity=queue,release=str(worker.RELEASE),
                 revision=worker.RELEASE.name,schema=plan.schema(arm),tau=None,probe_result_sha=None,
                 python=sys.executable,peer_root=str(peer),reserve_bytes=plan.RESERVE[arm],
                 sources="pinned",**plan.roots(root.parent,arm))
        write(root/"plan.json",p)
        runtime=Mock()
        runtime.latest.return_value=0
        g=control.Guardian(root,client,runtime)
        assert g.tick()["status"]=="OPEN"
        s,j,f=race.bound(root,arm,shadow)
        req=read(f/"request.json")
        assert req["nodes"]==n and req["hours"]==4 and j["queue"]==queue
        assert req["limit"]==2 and req["start"]==0 and req["stage"]=="probe"
        assert f"#PBS -l select={n}\n" in (f/"stage.pbs").read_text()
        assert j["name"].startswith("0390_")
        for key,value in (("nodes",2),("nodes",7-n),("hours",24),("stage","train"),
                          ("root",str(tmp_path/arm)),("queue","reserved" if shadow else "spot")):
            with pytest.raises(RuntimeError):
                worker.render({**req,key:value})
    assert race.step(base,arm,client,{})=="wait"
    assert calibration.eligible(base)==set()
    assert not (base/"flex_calibration.json").exists()
    assert len(client.calls)==2
