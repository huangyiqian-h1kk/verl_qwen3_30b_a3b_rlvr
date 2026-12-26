"""Transition of immutable, already queued SPOT probes to dual-queue scheduling."""
from pathlib import Path

import pytest
from d3_mopd import pbs
from d3_mopd.pbs import read, write, sha
from d4_teachers.common import digest
from direct_verl import cost_control as c, cost_legacy as legacy


class Client:
    def __init__(self):
        self.rows = {}
        self.cancels = []

    def observe(self, job):
        return dict(self.rows[job["id"]], Resource_List=dict(nodect=job["nodes"]))

    def cancel_queued(self, job, authorize=None):
        assert authorize()
        assert (Path(job["folder"]).parents[1]/"STOP").exists()
        self.cancels.append(job["id"])

    def reconcile(self, job):
        return read(Path(job["folder"])/"submitted.json")["id"]


def _make(root, case, queue, attempt, jid):
    f = root/case/"attempts"/attempt
    n,h,_,name = c.RESOURCES[case]
    req = dict(queue=queue, cost_case=case, cost_method=case+"_probe", root=str(root/case),
               revision=c.REV if queue=="reserved" else legacy.REV,
               nodes=n, hours=h, job_name=name, cost_marker=c.MARKER)
    req.update(identity=digest(req), folder=str(f))
    write(f/"request.json", req)
    write(f/"stage.pbs", f"#PBS -q {queue}")
    job = dict(folder=str(f), name=name, queue=queue, nodes=n, hours=h,
               script_sha=sha(f/"stage.pbs"), request_sha=sha(f/"request.json"))
    write(f/"submitted.json", dict(id=jid))
    write(f/"intent.json", dict(job=job))
    write(root/case/f"{queue}.json", job)
    return req


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(c, "BASE", tmp_path.resolve()/"new")
    old = legacy._base(c)
    client = Client()
    write(old/"prepared.json",dict(revision=legacy.REV))
    write(old/"enabled.json",dict(proof=sha(old/"prepared.json")))
    for case in legacy.FOLLOW:
        (old/case).mkdir()
    for case,(jid,token,_) in legacy.PINS.items():
        req = _make(old,case,"spot",token,jid)
        monkeypatch.setitem(legacy.PINS,case,(jid,token,req["identity"]))
        client.rows[jid] = dict(job_state="Q")
    return old,client


def start_reserved(case, client, monkeypatch):
    req = _make(c.BASE,case,"reserved","b"*32,"899.pbs1")
    write(Path(req["folder"])/"boot.json",dict(id="899.pbs1"))
    monkeypatch.setenv("PBS_JOBID","899.pbs1")
    client.rows["899.pbs1"]=dict(job_state="R")


def test_keep_old_queues(env):
    old,client=env
    for _ in range(2):
        assert legacy.prepare_legacy(client) == dict(single="waiting",dual="waiting")
    assert not client.cancels
    for case in ("single","dual"):
        assert not (old/case/"STOP").exists()
        assert not legacy.retirement_pending(case)
    assert all((old/k/"STOP").exists() for k in legacy.FOLLOW)
    with pytest.raises(pbs.Unknown):
        legacy.prepare_legacy(client, replace=True)


def test_reject_bad_binding(env):
    old,client=env
    write(old/"single/spot.json",dict(folder="/tmp"))
    with pytest.raises(pbs.Unknown):
        legacy.prepare_legacy(client)
    assert not (old/"d3/STOP").exists()


def test_reserved_cannot_retire_until_it_runs(env,monkeypatch):
    old,client=env
    legacy.prepare_legacy(client)
    with pytest.raises(pbs.Unknown):
        legacy.inspect_legacy("single",client,retire=True)
    start_reserved("single",client,monkeypatch)
    client.rows["899.pbs1"]["job_state"]="Q"
    with pytest.raises(pbs.Unknown):
        legacy.inspect_legacy("single",client,retire=True)
    assert not client.cancels and not (old/"single/STOP").exists()


def test_legacy_won(env,monkeypatch):
    old,client=env
    jid,token,_=legacy.PINS["dual"]
    client.rows[jid]["job_state"]="R"
    assert legacy.prepare_legacy(client)["dual"] == "active"
    start_reserved("dual",client,monkeypatch)
    assert legacy.inspect_legacy("dual",client,retire=True) == "active"
    assert not client.cancels and not (old/"dual/STOP").exists()
    client.rows[jid]["job_state"]="Q"
    write(old/"dual/attempts"/token/"boot.json",dict(id=jid))
    assert legacy.inspect_legacy("dual",client,retire=True) == "active"
    assert not client.cancels and not legacy.retirement_pending("dual")


def test_retire_matching_queued_and_stop_after_both(env,monkeypatch):
    old,client=env
    legacy.prepare_legacy(client)
    for case,(jid,token,_) in legacy.PINS.items():
        start_reserved(case,client,monkeypatch)
        assert legacy.inspect_legacy(case,client,retire=True)=="active"
        assert client.cancels[-1]==jid and legacy.retirement_pending(case)
        client.rows[jid]["job_state"]="R"
        assert legacy.inspect_legacy(case,client)=="active"
        client.rows[jid]=dict(job_state="F",Exit_status=271)
        assert legacy.inspect_legacy(case,client) is None
        assert not legacy.retirement_pending(case) and not (old/"STOP").exists()
        (old/case/"spot.json").unlink()
    assert legacy.inspect_legacy("vanilla",client) is None
    assert (old/"STOP").exists() and len(client.cancels)==2


def test_block_old_failure(env):
    old,client=env
    jid,token,_=legacy.PINS["single"]
    client.rows[jid]=dict(job_state="F",Exit_status=1)
    assert legacy.prepare_legacy(client)["single"]=="blocked"
    assert read(c.BASE/"single/blocked.json")["id"]==jid


def test_import_verified_pass(env):
    old,client=env
    jid,token,identity=legacy.PINS["dual"]
    client.rows[jid]=dict(job_state="F",Exit_status=0)
    f=old/"dual/attempts"/token
    files=["resume.json","driver_done.json"]+[f"{key}_{i}.json" for i in range(171,175)
           for key in ("update","sync","cost_step")]
    for name in files:
        write(f/name,dict(name=name))
    common=dict(status="PASS",identity=identity,step=174,nodes=2)
    report=dict(common,case="dual",method="dual_probe",native_seconds=[5,5,5],
                split_seconds=[3,4,6],measured_steps=[172,173,174])
    write(f/"cost_summary.json",report)
    write(f/"result.json",dict(common,cost_case="dual",cost_method="dual_probe"))
    proof={k:sha(f/k) for k in files+["result.json","cost_summary.json"]}
    proof["choice"]=c.decision(report)
    write(f/"accepted.json",dict(id=jid,proof=proof))
    assert legacy.prepare_legacy(client)["dual"]=="pass"
    rec=read(c.BASE/"dual/legacy_pass.json")
    assert legacy.verified_choice(rec)=="split"
    with pytest.raises(pbs.Unknown):
        legacy.verified_choice(dict(rec,choice="native"))
    write(f/"update_172.json",dict(changed=True))
    with pytest.raises(pbs.Unknown):
        legacy.verified_choice(rec)


def test_q_to_r_during_replacement_check(env, monkeypatch):
    old,client=env
    legacy.prepare_legacy(client)
    start_reserved("single",client,monkeypatch)
    jid = legacy.PINS["single"][0]
    observe = client.observe

    def racing(job):
        if job["id"] == "899.pbs1":
            client.rows[jid]["job_state"]="R"
        return observe(job)

    monkeypatch.setattr(client,"observe",racing)
    assert legacy.inspect_legacy("single",client,retire=True)=="active"
    assert not legacy.retirement_pending("single")
    assert not client.cancels and not (old/"single/STOP").exists()


def test_foreign_reserved_replacement_blocked(env, monkeypatch):
    old,client=env
    legacy.prepare_legacy(client)
    start_reserved("single",client,monkeypatch)
    monkeypatch.setenv("PBS_JOBID","777.pbs1")
    with pytest.raises(pbs.Unknown):
        legacy.inspect_legacy("single",client,retire=True)
    assert not client.cancels and not (old/"single/STOP").exists()


def test_external_never_resumes_while_owner_lock_held(env):
    old,client=env
    legacy.prepare_legacy(client)
    jid = legacy.PINS["dual"][0]
    client.rows[jid]=dict(job_state="F",Exit_status=271,comment="deleted at request of root@login1")
    for key in ("writer.lock","mpi.lock"):
        with pbs.lock(old/"dual"/key):
            assert legacy.inspect_legacy("dual",client)=="active"
            assert not (old/"dual/STOP").exists()
    assert legacy.inspect_legacy("dual",client) is None
    assert (old/"dual/STOP").exists()
    assert not (c.BASE/"dual/blocked.json").exists()


def test_old_downstream_submission_before_transition(env):
    old,client=env
    write(old/"d3/attempts"/("a"*32)/"intent.json",dict(pending=True))
    with pytest.raises(pbs.Unknown):
        legacy.prepare_legacy(client)
    assert not (old/"vanilla/STOP").exists()
    assert not (c.BASE/"legacy.json").exists()


def test_login_supervisor_can_retire_only_with_valid_lease_and_boot(env, monkeypatch):
    old,client=env
    legacy.prepare_legacy(client)
    start_reserved("single",client,monkeypatch)
    monkeypatch.delenv("PBS_JOBID",raising=False)
    proc=c.cw.process()
    write(c.BASE/"supervisor.json",proc)
    with pytest.raises(pbs.Unknown):
        legacy.inspect_legacy("single",client,retire=True)
    with pbs.lock(c.BASE/"supervisor.lock"):
        for wrong in (dict(proc,pid=proc["pid"]+1),dict(proc,host="other-host")):
            write(c.BASE/"supervisor.json",wrong)
            with pytest.raises(pbs.Unknown):
                legacy.inspect_legacy("single",client,retire=True)
        write(c.BASE/"supervisor.json",proc)
        boot=Path(read(c.BASE/"single/reserved.json")["folder"])/"boot.json"
        boot.unlink()
        with pytest.raises(pbs.Unknown):
            legacy.inspect_legacy("single",client,retire=True)
        write(boot,dict(id="899.pbs1"))
        client.rows["899.pbs1"]["job_state"]="Q"
        with pytest.raises(pbs.Unknown):
            legacy.inspect_legacy("single",client,retire=True)
        assert not client.cancels and not (old/"single/STOP").exists()
        client.rows["899.pbs1"]["job_state"]="R"
        assert legacy.inspect_legacy("single",client,retire=True)=="active"
    assert client.cancels == [legacy.PINS["single"][0]]
    assert legacy.retirement_pending("single")
