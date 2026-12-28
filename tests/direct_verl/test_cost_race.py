from pathlib import Path
import time
import pytest
from d3_mopd import pbs
from d3_mopd.pbs import write,read,lock
from direct_verl import cost_control as c, cost_race as race, cost_checkpoint as cp, cost_legacy as lg
from test_cost_control import ref

# PBS comment recorded for the interrupted dual probe 3317156.pbs1.
ADMIN_RUN = (
    "Job run at Sun Dec 27 at 06:37 on "
    "(hnode621[0]:njobs_rt_HF=1:ngpus=4:mem=1006632960kb:ncpus=96+"
    "hnode621[1]:ngpus=4:mem=1006632960kb:ncpus=96)+"
    "(hnode623[0]:njobs_rt_HF=1:ngpus=4:mem=1006632960kb:ncpus=96+"
    "hnode623[1]:ngpus=4:mem=1006632960kb:ncpus=96) and terminated by root@login2"
)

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

@pytest.mark.parametrize("comment", ["Job deleted at request of root@login2", ADMIN_RUN])
def test_admin_deletion_reserved_then_resume(sim,monkeypatch,comment):
    r,m=sim
    race.cycle("dual",m)
    fr,rr,jr=start(r,m,"reserved")
    assert race.acquire(rr,jr,m)
    m.states[jr]=dict(job_state="F",Exit_status=271,comment=comment)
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

@pytest.mark.parametrize("status,code,comment", [
    ("F",271,ADMIN_RUN.replace("root@", "user@")),
    ("F",271,ADMIN_RUN + " after an application failure"),
    ("F",271,"unexpected prefix " + ADMIN_RUN),
    ("F",271,"Job run at invalid on (invalid) and terminated by root@login2"),
    ("F",None,ADMIN_RUN), ("F",1,ADMIN_RUN), ("F",0,ADMIN_RUN), ("R",271,ADMIN_RUN),
])
def test_long_pbs_comment_requires_terminal_admin_evidence(tmp_path,status,code,comment):
    row=dict(job_state=status,Exit_status=code,comment=comment)
    assert race.external(row,tmp_path,MockPBS(tmp_path),"3317156.pbs1") is None

@pytest.mark.parametrize("error", ["worker_error.json","gpu_node_0.json","cuda_runtime_1.json"])
def test_long_pbs_comment_does_not_override_local_failure(tmp_path,error):
    write(tmp_path/error,dict(status="FAIL"))
    row=dict(job_state="F",Exit_status=271,comment=ADMIN_RUN)
    assert race.external(row,tmp_path,MockPBS(tmp_path),"3317156.pbs1") is None

@pytest.mark.parametrize("comment", ["Job deleted at request of root@login2", ADMIN_RUN])
def test_failure_halts_race_and_retires_queued_peer(sim,comment):
    r,m=sim
    race.cycle("dual",m)
    fr,rr,jr=start(r,m,"reserved")
    assert race.acquire(rr,jr,m)
    write(fr/"result.json",dict(status="FAIL",error="CUDA out of memory"))
    m.states[jr]=dict(job_state="F",Exit_status=271,comment=comment)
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


# Redacted Ray 2.55.1 signature from the aborted Reserved probe 3323103.
RAY_NODE = (
    "The actor died unexpectedly before finishing this task.\n"
    "\tclass_name: Runner\n\tactor_id: abc123\n\tpid: 123\n"
    "\tnamespace: test\n\tip: 127.0.0.1\n"
    "The actor died because its node has died. Node Id: abc123\n"
    "\tthe actor's node was terminated expectedly: received SIGTERM"
)
NEVER_RAN = "\nThe actor never ran - it was cancelled before it started running."


def ray_failure(identity, error=RAY_NODE + NEVER_RAN):
    return dict(status="FAIL", identity=identity, error=error,
                traceback="Traceback (most recent call last):\n    raise value\n"
                          "ray.exceptions.ActorDiedError: " + error + "\n")


@pytest.mark.parametrize("suffix", [NEVER_RAN, ""])
def test_ray_node_admin_retry_preserves_spot_and_cooldown(sim, suffix):
    root, client = sim
    race.cycle("dual", client)
    spot = read(root/"spot.json")
    f, req, jid = start(root, client, "reserved")
    assert race.acquire(req, jid, client)
    write(f/"result.json", ray_failure(req["identity"], RAY_NODE + suffix))
    client.states[jid] = dict(job_state="F", Exit_status=271, comment=ADMIN_RUN)
    race.cycle("dual", client)
    assert read(f/"terminal.json")["outcome"] == "ADMIN"
    assert read(root/"reserved_retry.json")["after"] > time.time() + 1190
    assert not race.done("dual") and not race.done("vanilla") and not race.done("d3")
    assert not (root/"blocked.json").exists() and not (root/"owner.json").exists()
    race.cycle("dual", client)
    assert len(client.calls) == 2 and not (root/"reserved.json").exists()
    write(root/"reserved_retry.json", dict(after=0))
    race.cycle("dual", client)
    assert len(client.calls) == 3 and read(root/"spot.json") == spot
    assert read(root/"reserved.json")["folder"] != str(f)
    assert all(call[0] == "qsub" for call in client.calls)


@pytest.mark.parametrize("bad", [
    "wrong-id", "no-identity", "trace", "nested", "mismatch", "oom", "sigkill",
    "worker", "cuda", "gpu", "not-final", "other-exit", "non-admin", "no-evidence"
])
def test_ray_node_failure_needs_explicit_consistent_evidence(tmp_path, bad):
    result = ray_failure("right")
    row = dict(job_state="F", Exit_status=271, comment=ADMIN_RUN)
    if bad == "wrong-id":
        result["identity"] = "other"
    if bad == "no-identity":
        result.pop("identity")
    else:
        write(tmp_path/"request.json", dict(identity="right"))
    if bad == "trace":
        result["traceback"] = result["traceback"].replace("ActorDiedError", "RayTaskError")
    if bad == "nested":
        result["traceback"] = "Traceback (most recent call last):\nRuntimeError\n" + result["traceback"]
    if bad == "mismatch":
        result["error"] = "CUDA out of memory"
    if bad == "oom":
        result = ray_failure("right", RAY_NODE + "\nRuntimeError: CUDA out of memory")
    if bad == "sigkill":
        result = ray_failure("right", RAY_NODE.replace("SIGTERM", "SIGKILL"))
    if bad in ("worker", "cuda", "gpu"):
        name = dict(worker="worker_error", cuda="cuda_runtime_0", gpu="gpu_node_1")[bad]
        write(tmp_path/(name + ".json"), dict(status="FAIL"))
    if bad == "not-final":
        row["job_state"] = "R"
    if bad == "other-exit":
        row["Exit_status"] = 1
    if bad == "non-admin":
        row["comment"] = ADMIN_RUN.replace("root@", "user@")
    if bad == "no-evidence":
        row["comment"] = "terminated by unknown"
    write(tmp_path/"result.json", result)
    assert race.external(row, tmp_path, MockPBS(tmp_path), "3323103.pbs1") is None
