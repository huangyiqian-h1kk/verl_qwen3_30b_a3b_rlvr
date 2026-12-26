from pathlib import Path
import time
import pytest
from d3_mopd import pbs
from d3_mopd.pbs import write,read,lock
from direct_verl import cost_control as c, cost_race as race, cost_checkpoint as cp, cost_legacy as lg
from test_cost_control import ref

class MockPBS(pbs.PBS):
    def __init__(self,base):
        super().__init__(base/"fake.jsonl")
        self.states={}
        self.calls=[]
    def command(self,argv,**kw):
        self.calls.append(argv)
        if argv[0]=="qsub":
            jid=f"{len(self.states)+1}.pbs1"
            self.states[jid]=dict(job_state="Q")
            return jid
        if argv[0]=="qdel":
            assert self.states[argv[1]]["job_state"]=="Q"
            self.states[argv[1]]=dict(job_state="F")
            return ""
        raise AssertionError(argv)
    def observe(self,job):
        return self.states[job["id"]]
    def storage(self):
        return dict(headroom=5e12)

@pytest.fixture
def sim(ref,monkeypatch):
    monkeypatch.setattr(c,"admission",lambda client,case:None)
    monkeypatch.setattr(c,"inputs",lambda req:None)
    monkeypatch.setattr(cp,"latest",lambda req:None)
    monkeypatch.setattr(cp,"cleanup_partial",lambda req:None)
    write(ref/"prepared.json",{})
    write(ref/"enabled.json",dict(proof=pbs.sha(ref/"prepared.json")))
    return ref/"dual", MockPBS(ref)

def start(r,m,q):
    f=Path(read(r/(q+".json"))["folder"])
    req=read(f/"request.json")
    jid=read(f/"submitted.json")["id"]
    write(f/"boot.json",dict(id=jid))
    m.states[jid]=dict(job_state="R")
    return f,req,jid

def test_old_position_untouched_until_confirmed_reserved_boot(sim,monkeypatch):
    r,m=sim
    write(c.BASE/"legacy.json",{})
    def prior(case,client,retire=False):
        if not retire:
            return "waiting"
        write(r/"legacy_done.json",dict(outcome=None))
    monkeypatch.setattr(lg,"inspect_legacy",prior)
    monkeypatch.setattr(lg,"retirement_pending",lambda k:False)
    race.cycle("dual",m)
    race.cycle("dual",m)
    assert len(m.calls)==1 and (r/"reserved.json").exists()
    f,req,jid=start(r,m,"reserved")
    assert race.acquire(req,jid,m) is None
    race.cycle("dual",m)
    assert len(m.calls)==2 and (r/"spot.json").exists()
    assert race.acquire(req,jid,m) is True
    assert read(f/"restore.json")["step"]==170

def test_both_boot_spot_wins(sim):
    r,m=sim
    race.cycle("dual",m)
    fr,rr,jr=start(r,m,"reserved")
    fs,rs,js=start(r,m,"spot")
    assert rs["identity"]==rr["identity"] and rs["queue"]!=rr["queue"]
    assert race.acquire(rr,jr,m) is False
    assert race.acquire(rs,js,m) is True
    m.states[jr]=dict(job_state="F",Exit_status=0)
    race.cycle("dual",m)
    assert not (r/"reserved.json").exists() and read(r/"owner.json")["id"]==js
    assert len(m.calls)==2 and not (r/"blocked.json").exists()

def test_spot_begins_only_after_verified_yield_and_both_locks(sim,monkeypatch):
    r,m=sim
    race.cycle("dual",m)
    fr,rr,jr=start(r,m,"reserved")
    assert race.acquire(rr,jr,m)
    fs,rs,js=start(r,m,"spot")
    assert race.acquire(rs,js,m) is None and read(r/"handoff.json")["attempt"]==fr.name
    saved=dict(step=172,attempt=fr.name,identity=rr["identity"])
    monkeypatch.setattr(cp,"latest",lambda req:saved)
    write(fr/"yield.json",saved)
    write(fr/"result.json",dict(status="YIELDED"))
    race.cycle("dual",m)
    assert race.acquire(rs,js,m) is None
    m.states[jr]=dict(job_state="F",Exit_status=0)
    for lease in ["writer","mpi"]:
        with lock(r/(lease+".lock")):
            race.cycle("dual",m)
            assert race.acquire(rs,js,m) is None
    race.cycle("dual",m)
    assert not (r/"handoff.json").exists()
    assert race.acquire(rs,js,m) is True and read(fs/"restore.json")==saved
    assert read(r/"owner.json")["id"]==js and len(m.calls)==2

def test_admin_deletion_reserved_then_resume(sim,monkeypatch):
    r,m=sim
    race.cycle("dual",m)
    fr,rr,jr=start(r,m,"reserved")
    assert race.acquire(rr,jr,m)
    m.states[jr]=dict(job_state="F",Exit_status=271,comment="Job deleted at request of root@login2")
    saved=dict(step=172,attempt=fr.name,identity=rr["identity"])
    monkeypatch.setattr(cp,"latest",lambda req:saved)
    race.cycle("dual",m)
    assert not (r/"reserved.json").exists() and (r/"spot.json").exists()
    assert read(r/"reserved_retry.json")["after"]>time.time()+1190
    write(r/"reserved_retry.json",dict(after=0))
    race.cycle("dual",m)
    f2,r2,j2=start(r,m,"reserved")
    assert j2!=jr and race.acquire(r2,j2,m) and read(f2/"restore.json")==saved
    assert len(m.calls)==3

def test_failure_halts_race_and_retires_queued_peer(sim):
    r,m=sim
    race.cycle("dual",m)
    fr,rr,jr=start(r,m,"reserved")
    assert race.acquire(rr,jr,m)
    write(fr/"result.json",dict(status="FAIL",error="CUDA out of memory"))
    m.states[jr]=dict(job_state="F",Exit_status=271,comment="Job deleted at request of root@login2")
    for _ in range(3):race.cycle("dual",m)
    assert read(r/"blocked.json")["id"]==jr and race.done("dual") and not c.enabled("d3")
    assert len(m.calls)==3 and m.calls[-1]==["qdel","2.pbs1"]

def test_no_duplicate_on_ambiguous_spot(sim,monkeypatch):
    r,m=sim
    race.cycle("dual",m)
    f=Path(read(r/"spot.json")["folder"])
    (f/"submitted.json").unlink()
    monkeypatch.setattr(m,"live",lambda *args,**kw:{})
    with pytest.raises(pbs.Unknown,match="ambiguous"):
        race.cycle("dual",m)
    assert len(m.calls)==2

def test_spot_winner_revokes_reserved_before_qdel(sim):
    r,m=sim
    race.cycle("dual",m)
    queued=Path(read(r/"reserved.json")["folder"])
    fs,rs,js=start(r,m,"spot")
    assert race.acquire(rs,js,m)
    race.cycle("dual",m)
    assert m.calls[-1]==["qdel","1.pbs1"] and (queued/"revoked.json").exists()
    assert race.acquire(read(queued/"request.json"),"1.pbs1",m) is False
    assert read(r/"owner.json")["id"]==js
