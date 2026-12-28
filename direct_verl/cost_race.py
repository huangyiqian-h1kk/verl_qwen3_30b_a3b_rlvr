"""Queue arbitration for the four finite, isolated cost comparisons only.

The serialisation point for admission, handoff requests and terminal records is
<case>/dispatch.lock. Only the registered worker can acquire mpi.lock. A new
worker may start MPI only after the old PBS allocation is terminal and both
the MPI and writer leases are free. No termination of a running writer.
"""
from pathlib import Path
import os
import pwd
import re
import socket
import time
import uuid

from d3_mopd import pbs
from d3_mopd.pbs import active, check, event, lock, read, sha, stamp, write
from . import cost_control as c

def passed(case):
    return any((c.BASE/case/name).exists() for name in ("pass.json","legacy_pass.json"))


def done(case):
    root = c.BASE/case
    if any((root/(q+".json")).exists() for q in c.QUEUES) or (root/"owner.json").exists():
        return False
    if (root/"pass.json").exists():
        return (root/"cleanup_done.json").exists()
    return (passed(case) or (root/"blocked.json").exists() or
            (case in ("vanilla","d3") and (c.BASE/"dual/blocked.json").exists()))


def snapshot():
    out = dict(revision=c.REV,finished=read(c.BASE/"finished.json"),cases={})
    for k in ("supervisor","watcher"):
        out[k] = dict(process=read(c.BASE/(k+".json")),locked=active(c.BASE/(k+".lock")))
    for case in c.CASES:
        r = c.BASE/case
        d = out["cases"][case] = dict(method=c.choice(case),jobs={})
        for key in ("owner","pass","legacy_pass","blocked","handoff","poll","cleanup_done"):
            d[key] = read(r/(key+".json"))
        for q in c.QUEUES:
            job = read(r/(q+".json"))
            if job:
                f = Path(job["folder"])
                d["jobs"][q] = dict(id=read(f/"submitted.json",{}).get("id"),attempt=f.name,
                    started=read(f/"boot.json"),restore=read(f/"restore.json"),pbs=read(f/"pbs_state.json"),
                    worker=read(f/"worker_heartbeat.json"),updates=sorted(a.stem for a in f.glob("update_*.json")))
    return out


def submit(case,client,q):
    r = c.BASE/case
    path = r/(q+".json")
    owner = read(r/"owner.json")
    check(q in c.QUEUES and c.enabled(case) and not path.exists()
          and (not owner or (q=="spot" and owner["queue"]=="reserved")), "inactive or occupied case")
    if q=="spot":
        c.admission(client,case)
    else:
        check(client.storage()["headroom"]>=c.SPACE,"insufficient cost space")
    req = c.build(case,c.choice(case),uuid.uuid4().hex,q)
    c.inputs(req)
    f = Path(req["folder"])
    f.mkdir(parents=True,exist_ok=False)
    write(f/"request.json",req)
    write(f/"stage.pbs",c.cw.render(req))
    job=c.job_for(req)
    write(path,job)
    jid=client.submit(job,continuation=lambda j:j==job and c.enabled(case) and read(path)==job)
    event(c.BASE/"events.jsonl","SUBMITTED",case=case,queue=q,id=jid,attempt=f.name,method=req["cost_method"])


def _bound(case,q,job):
    r = c.BASE/case
    f=Path(job["folder"])
    check(f.parent==r/"attempts" and f.resolve(strict=True)==f,"foreign benchmark directory")
    req=read(f/"request.json")
    check(req==c.build(case,c.choice(case),f.name,q) and job==c.job_for(req)
          and (f/"stage.pbs").read_text()==c.cw.render(req),"dispatch changed")
    return req,f


def _ray_node_sigterm(result):
    """A dead actor alone does not establish a scheduler termination."""
    trace = result.get("traceback")
    error = result.get("error")
    if not isinstance(trace, str) or not isinstance(error, str):
        return False
    # Ray can report this both before the Runner starts and during a task.
    # Match the final exception and its complete message in the same receipt.
    return (trace.count("Traceback (most recent call last):") == 1
            and trace.rstrip().endswith("\nray.exceptions.ActorDiedError: " + error.rstrip())
            and re.fullmatch(
                r"The actor died unexpectedly before finishing this task\.\n"
                r"(?:[ \t]+(?:class_name|actor_id|pid|namespace|ip): [^\r\n]+\n)*"
                r"The actor died because its node has died\. Node Id: [0-9a-f]+\n"
                r"[ \t]*the actor's node was terminated expectedly: received SIGTERM"
                r"(?:\nThe actor never ran - it was cancelled before it started running\.)?",
                error.rstrip()) is not None)


def external(row,f,client,jid):
    """Exit codes alone are insufficient. Require scheduler attribution."""
    code = str(row.get("Exit_status"))
    comment = " ".join(str(row.get("comment","")).split())
    if (f/"worker_error.json").exists() or any(
        read(p,{}).get("status")=="FAIL" for k in ("gpu_node","cuda_runtime") for p in f.glob(k+"_*.json")
    ):
        return None
    result = read(f/"result.json",{})
    if result.get("status")=="FAIL":
        from d4_mopd.job_exit import ray_exit_trace
        details=result.get("exit_details") or {}
        bridge=ray_exit_trace(result)
        direct=(details.get("type")=="SystemExit" and details.get("code")==15
                and "in sigterm_handler" in result.get("traceback",""))
        identity = read(f/"request.json",{}).get("identity")
        if not identity or result.get("identity") != identity:
            return None
        if not (bridge or direct) and not (
                row.get("job_state") == "F" and code == "271" and _ray_node_sigterm(result)):
            return None
    if code=="-29" and re.search("walltime|wall time",comment,re.I):
        return "WALLTIME"
    if code not in ("271","265","-11","-10","143","137","-9") and not (
            code=="None" and not row.get("stime") and not row.get("resources_used")):
        return None
    pattern = r"(?:terminated by|Job (?:to be )?deleted at request of) root@[\w.-]+"
    if re.fullmatch(pattern,comment,re.I):
        return "ADMIN"
    # ABCI appends the termination to the original placement for running jobs.
    # Require the entire PBS sentence and the observed terminal SIGTERM code.
    if row.get("job_state")=="F" and code=="271" and re.fullmatch(
            r"Job run at [A-Za-z]{3} [A-Za-z]{3} \d{1,2} at \d{2}:\d{2} on "
            r"\(hnode\d+[\w:=+.\[\]-]+\)(?:\+\(hnode\d+[\w:=+.\[\]-]+\))* "
            r"and terminated by root@login\d+", comment):
        return "ADMIN"
    if re.search("request of|terminated by|deleted by",comment,re.I):
        return None
    trace=client.command(["tracejob","-n","2",jid])
    headers=re.findall(r"^\s*Job:\s*(\S+)",trace,re.M)
    removals=[" ".join(line.split()) for line in trace.splitlines() if "deleted at request" in line]
    if headers in ([],[jid]) and len(removals)==1 and re.fullmatch(
            r"\d\d/\d\d/\d{4} \d\d:\d\d:\d\d S "+pattern, removals[0]):
        return "ADMIN"
    return None


def _retry(root,q,reason,delay):
    write(root/(q+"_retry.json"),dict(after=time.time()+delay,reason=reason,**stamp()))


def _revoke_waiter(client,job,jid,f):
    # Called under dispatch.lock. The worker checks the revocation inside the same lock.
    check(not (f/"owner.json").exists() and sha(f/"stage.pbs")==job["script_sha"],"cannot retire owner")
    row=client.observe(dict(job,id=jid))
    if row["job_state"] not in ("Q","H","W"):
        return
    write(f/"revoked.json",dict(id=jid,**stamp()))
    if client.observe(dict(job,id=jid))["job_state"] in ("Q","H","W"):
        client.command(["qdel",jid])


def reconcile(case,client,q):
    r=c.BASE/case
    path=r/(q+".json")
    job=read(path)
    if not job:
        return
    req,f=_bound(case,q,job)
    if (f/"rejected.json").exists() or not (f/"intent.json").exists():
        check(not any((f/k).exists() for k in ("submitted.json","boot.json","owner.json")),"ambiguous submission")
        _retry(r,q,"REJECTED",300)
        path.unlink()
        return
    check(read(f/"intent.json")["job"]==job,"foreign submission")
    jid=client.reconcile(job)
    row=client.observe(dict(job,id=jid))
    if row.get("Resource_List"):
        check(pbs.nodes_for(row)==req["nodes"],"node mismatch")
    record=dict(id=jid,state=row["job_state"],exit=str(row.get("Exit_status")),queue=q,
                resources=row.get("resources_used"),comment=row.get("comment"),attempt=f.name)
    write(f/"pbs_state.json",dict(record,**stamp()))
    owner=read(r/"owner.json")
    mine=bool(owner and owner["id"]==jid)
    if record["state"] not in pbs.TERMINAL:
        if not mine and (not c.enabled(case) or (q=="reserved" and owner and owner["queue"]=="spot")
                         or (f/"revoked.json").exists()):
            _revoke_waiter(client,job,jid,f)
        return
    if mine and (active(r/"mpi.lock") or active(r/"writer.lock")):
        return
    if mine:
        check(owner==read(f/"owner.json")==dict(owner,**job),"mismatched owner receipt")
    if (f/"terminal.json").exists():
        outcome=read(f/"terminal.json")["outcome"]
    elif not mine and ((f/"revoked.json").exists() or (f/"declined.json").exists()
                       or passed(case) or (r/"blocked.json").exists()):
        outcome="RETIRED"
    elif mine and record["exit"]=="0" and (f/"accepted.json").exists():
        proof=read(f/"accepted.json")
        check(proof["id"]==jid and proof["proof"]==c.results(req),"invalid cost receipt")
        outcome="PASS"
        write(r/"pass.json",dict(record,accepted=sha(f/"accepted.json"),**stamp()))
    elif mine and q=="reserved" and record["exit"]=="0" and (f/"yield.json").exists():
        from .cost_checkpoint import latest
        cp=latest(req)
        ticket=read(f/"yield.json")
        check(cp and cp["attempt"]==f.name==ticket["attempt"] and ticket["identity"]==req["identity"]
              and ticket["step"]==cp["step"] and read(f/"result.json")["status"]=="YIELDED",
              "missing complete handoff checkpoint")
        outcome="YIELDED"
        # No replacement Reserved while a verified successor is booting.
        _retry(r,q,outcome,120)
    else:
        reason=external(row,f,client,jid)
        if reason and (q=="reserved" or not (r/"external.json").exists()):
            outcome=reason
            if q=="spot":
                write(r/"external.json",dict(record,**stamp()))
            _retry(r,q,reason,1200 if q=="reserved" and reason=="ADMIN" else 60)
        else:
            outcome="BLOCKED"
            write(r/"blocked.json",dict(record,**stamp()))
    write(f/"terminal.json",dict(record,outcome=outcome,**stamp()))
    event(c.BASE/"events.jsonl",outcome,case=case,**record)
    ticket=read(r/"handoff.json",{})
    if ticket and (ticket["attempt"]==f.name or ticket["successor"]==jid):
        (r/"handoff.json").unlink()
    if mine:
        (r/"owner.json").unlink()
    path.unlink()
    if mine and outcome in ("WALLTIME","ADMIN","BLOCKED"):
        from .cost_checkpoint import cleanup_partial
        cleanup_partial(req)


def cycle(case,client):
    from .cost_legacy import inspect_legacy
    r=c.BASE/case
    old=None
    for q in c.QUEUES:
        reconcile(case,client,q)
    if case in ("single","dual"):
        from .cost_legacy import retirement_pending
        candidate=read(r/"reserved.json")
        f=Path(candidate["folder"]) if candidate else None
        awake=bool(f and (f/"boot.json").exists() and read(f/"pbs_state.json",{}).get("state")=="R")
        old=inspect_legacy(case,client,retire=awake)
        if old=="active" and not retirement_pending(case) and candidate:
            # The original SPOT probe won before our Reserved boot.
            job=candidate
            if (f/"submitted.json").is_file():
                _revoke_waiter(client,job,read(f/"submitted.json")["id"],f)
        write(r/"legacy_state.json",dict(state=old,retiring=retirement_pending(case),**stamp()))
    if (r/"pass.json").exists() and not (r/"cleanup_done.json").exists():
        from .cost_checkpoint import cleanup
        f=r/"attempts"/read(r/"pass.json")["attempt"]
        req=read(f/"request.json")
        c.inputs(req)
        cleanup(req)
        write(r/"cleanup_done.json",dict(identity=req["identity"],**stamp()))
    if not c.enabled(case) or old in ("pass","blocked","active"):
        return
    owner=read(r/"owner.json")
    if owner and owner["queue"]=="spot":
        return
    errors=[]
    for q in ("reserved","spot"):
        if q=="spot" and old=="waiting":
            continue
        if q=="reserved" and (owner or _spot_booting(r)):
            continue
        if not (r/(q+".json")).exists() and time.time()>=read(r/(q+"_retry.json"),{}).get("after",0):
            try:
                c.submit(case,client,q)
            except (pbs.Unknown, OSError, ValueError) as exc:
                errors.append((q,str(exc)))
    check(not errors,"queue request pending review "+str(errors))


def _spot_booting(root):
    candidate=read(root/"spot.json")
    return bool(candidate and (Path(candidate["folder"])/"boot.json").exists())


def _decline(f,jid,reason):
    write(f/"declined.json",dict(id=jid,reason=reason,**stamp()))
    return False


def acquire(req,jid,client):
    """One polling turn, always under dispatch.lock. None means wait, False means exit."""
    from .cost_checkpoint import latest
    root=Path(req["root"])
    f=Path(req["folder"])
    case,q=req["cost_case"],req["queue"]
    if not c.enabled(case) or (f/"revoked.json").exists():
        return _decline(f,jid,"revoked or already terminal")
    job=c.job_for(req)
    check(read(f/"intent.json")["job"]==job and client.reconcile(job)==jid
          and req["cost_method"]==c.choice(case) and read(root/(q+".json"))==job
          and not (f/"owner.json").exists(),"unbound benchmark worker")
    if case in ("single","dual") and (c.BASE/"legacy.json").exists():
        done_legacy=read(root/"legacy_done.json")
        if done_legacy is None:
            state=read(root/"legacy_state.json",{})
            if state.get("state")=="active" and not state.get("retiring"):
                return _decline(f,jid,"original SPOT running")
            return None
        check(done_legacy["outcome"] is None,"unexpected predecessor outcome")
    owner=read(root/"owner.json")
    if q=="reserved" and (owner or _spot_booting(root)):
        return _decline(f,jid,"SPOT took priority")
    if owner:
        check(q=="spot" and owner["queue"]=="reserved" and owner["id"]!=jid,"duplicate benchmark owner")
        ticket=read(root/"handoff.json")
        attempt=Path(owner["folder"]).name
        if not ticket:
            ticket=dict(attempt=attempt,source=owner["id"],successor=jid,identity=req["identity"],**stamp())
            write(root/"handoff.json",ticket)
            event(c.BASE/"events.jsonl","HANDOFF_REQUESTED",case=case,ticket=ticket)
        check(ticket["attempt"]==attempt and ticket["successor"]==jid,"second successor")
        return None
    if active(root/"writer.lock") or active(root/"mpi.lock"):
        return None
    cp=latest(req)
    step=cp["step"] if cp else req["start"]
    restore=dict(step=step,attempt=cp["attempt"] if cp else "",identity=req["identity"])
    write(f/"restore.json",restore)
    owner=dict(job,id=jid,**c.cw.process())
    write(f/"owner.json",owner)
    write(root/"owner.json",owner)
    event(c.BASE/"events.jsonl","START",case=case,id=jid,attempt=f.name,queue=q,restore=restore)
    return True


def worker(f):
    req=read(f/"request.json")
    c.inputs(req)
    root=Path(req["root"])
    jid=os.environ["PBS_JOBID"]
    check(str(f)==req["folder"] and pbs.ID.fullmatch(jid) and os.environ["PBS_JOBNAME"]==req["job_name"]
          and os.environ["PBS_QUEUE"]==pbs.QUEUES[req["queue"]] and pwd.getpwuid(os.getuid()).pw_name==pbs.ACCOUNT
          and os.environ.get("PBS_O_LOGNAME",pbs.ACCOUNT)==pbs.ACCOUNT, "unexpected owner or queue")
    hosts=list(dict.fromkeys(Path(os.environ["PBS_NODEFILE"]).read_text().split()))
    physical={h.split(".")[0] for h in hosts}
    check(len(hosts)==len(physical)==req["nodes"] and socket.gethostname().split(".")[0] in physical,
          "wrong benchmark allocation")
    client=pbs.PBS(f/"commands.jsonl")
    write(f/"boot.json",dict(id=jid,**c.cw.process()))
    while True:
        with lock(root/"dispatch.lock",wait=True):
            granted=acquire(req,jid,client)
        if granted is not None:
            break
        write(f/"waiting.json",dict(id=jid,**stamp()))
        time.sleep(10)
    if not granted:
        return 0
    write(f/"hosts","".join(h+"\n" for h in hosts))
    write(f/"python.txt",req["python"]+"\n")
    try:
        with lock(root/"mpi.lock") as lease:
            rc=c.cw.run_mpi(f,req,lease,client)
            if rc==0:
                c.inputs(req)
                check(read(f/"owner.json")==read(root/"owner.json")
                      and c.job_for(req)==read(root/(req["queue"]+".json")),"attempt binding changed")
                if (f/"yield.json").exists():
                    from .cost_checkpoint import latest
                    cp=latest(req)
                    check(req["queue"]=="reserved" and cp and cp["attempt"]==f.name
                          and read(f/"result.json")["status"]=="YIELDED","incomplete handoff")
                else:
                    write(f/"accepted.json",dict(id=jid,proof=c.results(req),**stamp()))
            return rc
    except BaseException as exc:
        write(f/"worker_error.json",dict(id=jid,error=repr(exc),**stamp()))
        raise
