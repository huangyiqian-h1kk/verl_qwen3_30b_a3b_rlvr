from pathlib import Path
from types import SimpleNamespace as Obj

import pytest

from d3_mopd import pbs
from direct_verl import control_worker as cw, cost_control as c


@pytest.fixture
def ref(tmp_path,monkeypatch):
    monkeypatch.setattr(c,"BASE",tmp_path/"run")
    monkeypatch.setattr(c,"SOURCE",tmp_path/"source")
    monkeypatch.setattr(c.plan,"sources",lambda: "test")
    keys=("manifest_id","manifest_sha","upstream","verl_src","tau","probe_result_sha","identity")
    pbs.write(c.SOURCE/"plan.json",dict(dict.fromkeys(keys,"id"),python="/usr/bin/python",manifest="/f/manifest.json"))
    return c.BASE


@pytest.mark.parametrize("case,method",[(k,v) for k in c.CASES for v in c.METHODS[k]])
def test_contract(ref,case,method):
    req=c.build(case,method,"a"*32)
    n,h,end,name=c.RESOURCES[case]
    assert req["start"]==170 and req["limit"]==end
    assert cw.allocation(req)==(n,h)
    s=cw.render(req)
    assert "#PBS -q rt_HF\n" in s and f"#PBS -l select={n}\n" in s and "#PBS -N 0390_cost_" in s
    assert "direct_verl.cost_control worker" in s and "direct_verl.control worker" not in s
    assert Path(req["cost_checkpoint"]).parent.parent==Path("/f/runs/domain_mix")
    for k,v in (("queue","reserved"),("stage","train"),("nodes",3),("root","/foreign"),("limit",200),
                ("folder",str(ref/"single")),("optimized_dual",True),("flex",False)):
        with pytest.raises(pbs.Unknown):
            cw.render(dict(req,**{k:v}))


def summary(xs):
    return dict(status="PASS",case="dual",method="dual_probe",measured_steps=[172,173,174],
                native_seconds=[10]*3,split_seconds=xs)


@pytest.mark.parametrize("xs,method", [([9,9,11],"split"),([9,9,14],"native"),([10,10,10],"native"),
                                        ([9,9,12],"native"),([1,11,11],"native")])
def test_conservative_choice(xs,method):
    assert c.decision(summary(xs))["method"]==method


@pytest.mark.parametrize("bad",[[1,2],[0,1,2],[float("inf"),1,2],[1,float("nan"),2]])
def test_incomplete(bad):
    with pytest.raises(pbs.Unknown):
        c.decision(summary(bad))


def test_gate_requires_terminal_verified_dual(ref):
    root=ref/"dual"
    token="a"*32
    f=root/"attempts"/token
    path=f/"cost_summary.json"
    data=summary([8,9,8])
    pbs.write(path,data)
    assert c.choice("d3") is None
    proof={"choice":c.decision(data),"cost_summary.json":pbs.sha(path)}
    pbs.write(f/"accepted.json",dict(proof=proof,id="2.pbs1"))
    assert c.choice("vanilla") is None
    rec=dict(attempt=token,id="2.pbs1",accepted=pbs.sha(f/"accepted.json"),state="R",exit="0")
    pbs.write(root/"pass.json",rec)
    with pytest.raises(pbs.Unknown):
        c.choice("d3")
    pbs.write(root/"pass.json",dict(rec,state="F"))
    assert c.choice("d3")==c.choice("vanilla")=="split"
    pbs.write(path,summary([1,1,1]))
    with pytest.raises(pbs.Unknown):
        c.choice("vanilla")


def test_admission_includes_queued_reservation(ref):
    row=dict(job_state="Q",queue="rt_HF",Resource_List=dict(nodect=2,walltime="24:00:00"))
    client=Obj(storage=lambda:dict(headroom=c.SPACE),points=lambda:(7100,50000),live=lambda:{"1":row})
    c.admission(client,"single")
    with pytest.raises(pbs.Unknown):
        c.admission(client,"dual")


def test_pending_job_never_resubmitted_and_failure_fences(ref,monkeypatch):
    monkeypatch.setattr(c,"inputs",lambda req: None)
    monkeypatch.setattr(c,"admission",lambda *args: None)
    pbs.write(ref/"prepared.json",{})
    pbs.write(ref/"enabled.json",dict(proof=pbs.sha(ref/"prepared.json")))
    client=pbs.PBS(ref/"cmd.jsonl")
    calls=[]
    def command(args,**kw):
        calls.append(args)
        return "1345.pbs1"
    monkeypatch.setattr(client,"command",command)
    monkeypatch.setattr(client,"observe",lambda job:dict(job_state="Q"))
    c.submit("dual",client)
    c.reconcile("dual",client)
    with pytest.raises(pbs.Unknown):
        c.submit("dual",client)
    assert len(calls)==1 and c.choice("vanilla") is None
    monkeypatch.setattr(client,"observe",lambda job:dict(job_state="F",Exit_status=1))
    c.reconcile("dual",client)
    assert not c.enabled("dual") and not c.enabled("d3") and c.enabled("single")
    assert pbs.read(ref/"dual/blocked.json")["id"]=="1345.pbs1"
