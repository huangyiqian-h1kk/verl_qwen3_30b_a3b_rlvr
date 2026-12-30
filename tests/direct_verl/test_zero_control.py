"""No existing experiment, checkpoint, or second writer can enter this probe."""
from pathlib import Path
import sys
import pytest

from direct_verl import p01_control as c, zero_control as z, pack22_math as m
from d3_mopd.curriculum import digest

sys.path.insert(0, str(Path(__file__).parent))
try:
    from test_p01_control import env, Client
finally:
    sys.path.pop(0)


@pytest.fixture
def root(env,monkeypatch):
    base = env / ("direct_pack0_" + c.REV)
    monkeypatch.setattr(c, "BASE", base)
    c.write(base/"prepared.json", dict(revision=c.REV, cases={"a0":"pinned"}))
    c.write(base/"enabled.json", dict(proof=c.sha(base/"prepared.json")))
    return base/"a0"


def test_only_zero_two_queue_one_writer(root,monkeypatch):
    cl=Client()
    for _ in range(2):
        for case in ["a0", *c.CASES]:
            c.cycle(case,cl)
    assert c.scheduled_cases()==("a0",)
    assert len(cl.jobs)==2 and {job["name"] for job in cl.jobs.values()}=={"0390_pk0_s","0390_pk0_r"}
    for job in cl.jobs.values():
        f=Path(job["folder"])
        req=c.read(f/"request.json")
        assert (req["schema"],req["start"],req["limit"],req["p01"])==(z.SCHEMA,0,1,"a0")
        assert f.parents[1]==root and "select=2" in (f/"stage.pbs").read_text()
        assert c.job_for(req)==job
    cl.rows["2.pbs1"]=dict(job_state="R")
    c.write(root/"owner.json",dict(id="2.pbs1",queue="reserved"))
    for n,mode in enumerate(m.ROUNDS[:4],1):
        c.write(root/"grad"/(mode+".json"),{})
        c.cycle("a0",cl)
        assert cl.retired==([] if n<4 else ["1.pbs1"])
    cl.rows["2.pbs1"]=dict(job_state="F",Exit_status=271,comment="terminated by root@login3")
    c.cycle("a0",cl)
    assert len(cl.jobs)==3 and cl.jobs["3.pbs1"]["queue"]=="spot"
    monkeypatch.setattr(c.time,"time",lambda:c.read(root/"reserved_retry.json")["after"]+1)
    c.cycle("a0",cl)
    assert len(cl.jobs)==4 and cl.jobs["4.pbs1"]["queue"]=="reserved"


def test_scope_and_foreign_inputs(root):
    for case in c.CASES:
        with pytest.raises(c.pbs.Unknown):
            c.build(case, "spot","e"*32)
    c.write(root.parent/"prepared.json",dict(revision=c.REV,cases={"a0":"pinned","b50":"other"}))
    with pytest.raises(c.pbs.Unknown):
        c.scheduled_cases()


@pytest.mark.parametrize("item",["checkpoints/global_step_0/model", "checkpoints/latest_checkpointed_iteration.txt",
                                  "h35.json","validation/step_10.json"])
def test_no_adoption_or_legacy_state(root,item):
    src=c.SOURCE/"a"
    for key in ["cpu_preflight.json","agent.yaml"]:
        c.write(src/key, "x")
    meta=c.pin("a0",src,{"arm":"a"})
    assert set(meta)=={"cpu_preflight.json","agent.yaml"} and not (root/"checkpoints").exists()
    c.write(root/item,{})
    with pytest.raises(c.pbs.Unknown):
        c.pin("a0",src,{"arm":"a"})


def test_cache_integrity(root,monkeypatch):
    from direct_verl import p01_rollout
    ids=[str(i) for i in range(2048)]
    cache=dict(batch_sha256=digest(ids), ordered_ids=digest(ids))
    def fake_read(path):
        if path.name=="scores.bin":
            return cache,None,"scores"
        return dict(row=int(path.stem),case="a0",version=0,sample_id=str(int(path.stem))),None,str(int(path.stem))
    monkeypatch.setattr(p01_rollout,"_read",fake_read)
    z.verify_cache(root,dict(cache,scores_sha256="scores"))
    with pytest.raises(c.pbs.Unknown):
        z.verify_cache(root,dict(cache,scores_sha256="other"))
